"""Clinical classification datasets backed by lazy NumPy windows."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from data_provider.npy_windows import NpyWindows, Recording, feature_files, read_labels
from data_provider.subject_splits import GROUP_COUNTS, disease_label, subject_splits
from utils.tools import get_channel_index


_COMPONENTS = {"ADFTD-RS", "ADFTD-PS"}
_ADFTD = _COMPONENTS | {"ADFTD"}


def _audited_adftd(root):
    manifest = root / "preprocessing.json"
    if not manifest.exists():
        return False
    with manifest.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    return (meta.get("rs_version"), meta.get("ps_version"), meta.get("source_sha256_table")) == (
        "1.0.9", "1.1.0", "subject_mapping_adftd_rs_ps.csv")


def _dataset_names(args, root, flag):
    fields = ("pretraining_datasets",) if flag == "PRETRAIN" else ("training_datasets", "testing_datasets")
    lists = [[s.strip() for s in getattr(args, field).split(",")] for field in fields]
    names = lists[-1] if flag in ("VAL", "TEST") else lists[0]
    family = set().union(*lists) & _ADFTD
    if not family:
        return names, False
    for requested in lists:
        if "ADFTD" in requested and _COMPONENTS.intersection(requested):
            raise ValueError("ADFTD already contains both conditions. Use ADFTD alone or request RS and PS.")
        if any(requested.count(name) > 1 for name in family):
            raise ValueError("The same ADFTD dataset was requested more than once")
    aligned = getattr(args, "adftd_aligned", False) or _audited_adftd(root)
    if len(family) > 1 and not aligned:
        raise ValueError("Cross-condition splitting requires aligned subject IDs. Use the merged ADFTD "
                         "dataset or pass --adftd_aligned when your condition folders share the IDs "
                         "and labels in ADFTD/Label/label.npy.")
    if _COMPONENTS.issubset(names):
        # Both conditions belong to the same subjects. Keep the first position among other datasets.
        first = min(names.index(name) for name in _COMPONENTS)
        names = [name for name in names if name not in _COMPONENTS]
        names.insert(first, "ADFTD")
    return names, aligned


class DiagnosisDataset(NpyWindows):
    dataset_name = None

    def __init__(self, args, root_path, flag=None, dataset_name=None, aligned=None):
        root = Path(root_path)
        name = dataset_name or self.dataset_name or root.name
        if name == "ADFTD" and dataset_name is None and root.name in _COMPONENTS:
            name = root.name
        print(f"[{flag} | {name}] Preparing subjects and indexing EEG windows...", flush=True)
        labels = read_labels(root / "Label" / "label.npy")
        canonical = labels
        if aligned is None and name in _ADFTD:
            aligned = getattr(args, "adftd_aligned", False) or _audited_adftd(root.parent)
        if name in _COMPONENTS and aligned:
            canonical = read_labels(root.parent / "ADFTD" / "Label" / "label.npy")
            if any(canonical.get(sid) != label for sid, label in labels.items()):
                raise ValueError(f"{root}: local labels disagree with the canonical ADFTD participant table")
        evaluation_ids = None
        if aligned and name in _ADFTD and args.cross_val == "loso" and flag.upper() != "PRETRAIN":
            evaluation = set(s.strip() for s in args.testing_datasets.split(",")) & _ADFTD
            if len(evaluation) == 1 and evaluation <= _COMPONENTS:
                # Drive both RS and PS folds from the IDs actually available at evaluation.
                condition = next(iter(evaluation))
                local = read_labels(root.parent / condition / "Label" / "label.npy")
                if any(canonical.get(sid) != label for sid, label in local.items()):
                    raise ValueError(f"{condition}: local labels disagree with canonical ADFTD labels")
                evaluation_ids = set(local)
        self.all_ids, self.train_ids, self.val_ids, self.test_ids = subject_splits(
            args, canonical, name, evaluation_ids=evaluation_ids)
        splits = {"PRETRAIN": self.all_ids, "TRAIN": self.train_ids, "VAL": self.val_ids, "TEST": self.test_ids}
        selected = set(splits[flag.upper()]).intersection(labels)
        mapped = {sid: disease_label(label, args.classify_choice) for sid, label in canonical.items()}
        # Fixed/MCCV historically stratify the documented clinical groups only.
        cohort = (set(self.train_ids) | set(self.val_ids) | set(self.test_ids)
                  if flag.upper() != "PRETRAIN" else set(self.all_ids))
        classes = {mapped[sid] for sid in cohort if mapped[sid] is not None}
        if not classes:
            raise ValueError(f"{root}: no eligible subjects for {args.classify_choice}")
        self.num_class = max(classes) + 1
        records = [Recording(path, (mapped[sid], sid)) for sid, path in feature_files(root / "Feature")
                   if sid in selected and mapped[sid] is not None]
        mask = getattr(args, "single_channel_mask", "none")
        channel = None
        if mask.lower() != "none":
            channel = get_channel_index(mask)
            if channel is None:
                raise ValueError(f"Unknown electrode {mask!r} in the ordered 19-channel montage")
        super().__init__(records, args.segment_length, args.overlapping,
                         normalize=not args.no_normalize, mask_channel=channel)
        self.subject_ids = sorted({rec.label[1] for rec in self.recordings})
        missing = {sid for sid in selected if mapped[sid] is not None} - set(self.subject_ids)
        if missing:
            raise ValueError(f"{root}: subjects without a usable window in {flag}: {sorted(missing)}")
        print(f"  Subject IDs ({len(self.subject_ids)}, local): {self.subject_ids}")
        excluded = sorted(sid for sid in selected if mapped[sid] is None)
        absent = sorted(set(splits[flag.upper()]) - selected)
        if excluded:
            print(f"  Excluded by {args.classify_choice}: {excluded}")
        if absent:
            print(f"  Assigned IDs absent from {name}: {absent}")
        remap = {label: disease_label(label, args.classify_choice) for label in sorted(set(labels.values()))}
        print("  Diagnosis labels: " + ", ".join(
            f"{old} -> {new if new is not None else 'excluded'}" for old, new in remap.items()))
        if self.continuous_recordings:
            print(f"  Continuous recordings: {self.continuous_recordings}, window={self.max_seq_len}, "
                  f"stride={self.stride} samples, overlap={args.overlapping:.1%}")
        presegmented = len(self.recordings) - self.continuous_recordings
        if presegmented:
            print(f"  Pre-segmented recordings: {presegmented}, original {self.max_seq_len}-sample windows")
        print(f"  Indexed {len(self)} windows: X={self.shape}, y={self.y.shape}", flush=True)


class MultiDatasetsLoader(ConcatDataset):
    single_dataset = False

    def __init__(self, args, root_path, flag=None):
        flag = flag.upper()
        if flag not in ("PRETRAIN", "TRAIN", "VAL", "TEST"):
            raise ValueError(f"Unknown data split {flag!r}")
        names, aligned = _dataset_names(args, Path(root_path), flag)
        if self.single_dataset and len(names) != 1:
            raise ValueError("SingleDataset requires exactly one dataset")
        if any(name not in GROUP_COUNTS for name in names):
            raise ValueError(f"Unknown dataset in {names}; available: {list(GROUP_COUNTS)}")

        datasets = []
        labels = []
        previous_max = -1
        offset = 0
        for dataset_id, name in enumerate(names, 1):
            dataset = DiagnosisDataset(args, Path(root_path) / name, flag, name, aligned)
            # Preserve original 1-based global IDs and also handle local IDs starting at 0.
            offset = max(offset, previous_max + 1 - min(dataset.all_ids))
            if offset:
                print(f"  {name} loader subject ID = local subject ID + {offset}", flush=True)
            y = np.column_stack((dataset.y, np.full(len(dataset), dataset_id, dtype=np.int64)))
            y[:, 1] += offset
            previous_max = offset + max(dataset.all_ids)
            offset += max(len(dataset.all_ids), max(dataset.all_ids))
            labels.append(y)
            datasets.append(dataset)
        if len({(d.max_seq_len, d.enc_in) for d in datasets}) > 1:
            raise ValueError("Datasets in one split must have the same window length and channel count")
        super().__init__(datasets)
        self.y = np.concatenate(labels)
        self.max_seq_len = datasets[0].max_seq_len
        self.enc_in = datasets[0].enc_in
        self.num_class = max(d.num_class for d in datasets)
        self.shape = (len(self), self.max_seq_len, self.enc_in)
        self.num_subjects = sum(len(dataset.subject_ids) for dataset in datasets)
        print(f"[{flag}] Ready: {self.num_subjects} subjects, {len(self)} windows, "
              f"X={self.shape}, y={self.y.shape}", flush=True)

    def __getitem__(self, index):
        x, _ = super().__getitem__(index)
        return x, torch.from_numpy(self.y[index])

    @property
    def X(self):
        return np.stack([self[i][0].numpy() for i in range(len(self))])


class SingleDatasetLoader(MultiDatasetsLoader):
    single_dataset = True
