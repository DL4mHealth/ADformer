"""Index continuous (T, C) and pre-segmented (N, T, C) NumPy recordings on disk."""
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset


def window_step(length, overlap):
    if length < 1 or not 0 <= overlap < 1:
        raise ValueError("segment_length must be positive and overlapping must lie in [0, 1)")
    step = int(length * (1 - overlap))
    if step < 1:
        raise ValueError("This overlap produces a stride below one sample; reduce overlapping.")
    return step


def read_labels(path):
    table = np.load(path, allow_pickle=False)
    if table.ndim != 2 or table.shape[1] < 2 or not len(table):
        raise ValueError(f"{path}: expected rows [diagnosis, subject_id]")
    values = table[:, :2]
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError(f"{path}: labels and subject IDs must be finite numbers")
    integers = values.astype(np.int64)
    if (integers != values).any() or (integers < 0).any():
        raise ValueError(f"{path}: labels and subject IDs must be nonnegative integers")
    labels = {}
    for diagnosis, subject in integers.tolist():
        if subject in labels and labels[subject] != diagnosis:
            raise ValueError(f"{path}: conflicting labels for subject {subject}")
        labels[subject] = diagnosis
    return labels


def feature_files(directory):
    """Accept AD_1.npy, sub-001.npy and 1.npy, as well as multiple recordings per ID."""
    for path in sorted(Path(directory).glob("*.npy")):
        if path.name.startswith("."):
            continue
        match = re.search(r"(?:^|[_-])(\d+)$", path.stem)
        if match is None:
            raise ValueError(f"{path}: expected a numeric subject ID at the end of the filename")
        yield int(match[1]), path


@lru_cache(maxsize=192)
def open_recording(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class Recording:
    path: Path
    label: tuple
    start: int = 0
    stop: int = None  # exclusive, in samples for 2-D input or epochs for 3-D input


class NpyWindows(Dataset):
    def __init__(self, recordings, length, overlap, normalize=True, mask_channel=None):
        self.normalize = normalize
        self.mask_channel = mask_channel
        self.stride = window_step(length, overlap)
        self.recordings = []
        self.continuous_recordings = 0
        self._ends = []
        shapes = set()
        counts = []
        for rec in recordings:
            array = open_recording(rec.path)
            if array.ndim not in (2, 3) or array.shape[-1] == 0:
                raise ValueError(f"{rec.path}: expected (T, C) or (N, T, C), got {array.shape}")
            stop = array.shape[0] if rec.stop is None else rec.stop
            if not 0 <= rec.start <= stop <= array.shape[0]:
                raise ValueError(f"{rec.path}: invalid recording interval [{rec.start}, {stop})")
            size = stop - rec.start
            count = (size - length) // self.stride + 1 if array.ndim == 2 else size
            if count < 1:
                continue
            shapes.add((length if array.ndim == 2 else array.shape[1], array.shape[-1]))
            self.recordings.append(rec)
            if array.ndim == 2:
                self.continuous_recordings += 1
            counts.append(count)
            self._ends.append(count + (self._ends[-1] if self._ends else 0))
        if not counts:
            raise ValueError("This split has no usable windows. Check the subject split and segment length.")
        if len(shapes) != 1:
            raise ValueError(f"Incompatible window dimensions (T, C) in one dataset: {sorted(shapes)}")
        self.max_seq_len, self.enc_in = shapes.pop()
        if mask_channel is not None and self.enc_in != 19:
            raise ValueError("Channel masking requires the project's ordered 19-channel montage")
        self.y = np.repeat(np.asarray([r.label for r in self.recordings], dtype=np.int64), counts, axis=0)
        self.shape = (len(self.y), self.max_seq_len, self.enc_in)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        record_index = bisect_right(self._ends, index)
        rec = self.recordings[record_index]
        local = index - (self._ends[record_index - 1] if record_index else 0)
        raw = open_recording(rec.path)
        if raw.ndim == 2:
            start = rec.start + local * self.stride
            sample = raw[start:start + self.max_seq_len]
        else:
            sample = raw[rec.start + local]
        x = np.array(sample, dtype=np.float32, order="C", copy=True)
        if self.normalize:
            scale = x.std(axis=0) + 1e-8
            x -= x.mean(axis=0)
            x /= scale
        if self.mask_channel is not None:
            x[:, self.mask_channel] = 0
        return torch.from_numpy(x), torch.from_numpy(self.y[index])

    @property
    def X(self):
        """Explicitly materialize all samples for older analysis notebooks."""
        return np.stack([self[i][0].numpy() for i in range(len(self))])
