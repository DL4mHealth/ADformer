"""Subject-disjoint clinical classification splits shared by all NumPy datasets."""
import random

from data_provider.npy_windows import read_labels


# Number of clinical groups in each dataset's original stratified split.
GROUP_COUNTS = {
    "ADFTD": 3, "ADFTD-RS": 3, "ADFTD-PS": 3, "BrainLat": 5,
    "CAUEEG": 3, "CAUEEG-Dementia": 3, "CNBPM": 3, "Cognision-rsEEG": 2, "P-ADIC": 5,
}


def disease_label(label, choice):
    if choice == "ad_vs_hc":
        return label if label in (0, 1) else None
    if choice == "ad_vs_nonad":
        return int(label == 1)
    if choice == "hc_vs_abnormal":
        return int(label != 0)
    if choice == "hc_ad_vd":
        return label if label < 3 else None
    if choice == "multi_class":
        return label
    raise ValueError(f"Unsupported classify_choice {choice!r}")


def subject_splits(args, labels, dataset, a=0.6, b=0.8, *, evaluation_ids=None):
    groups = [[sid for sid, label in labels.items() if label == cls]
              for cls in range(GROUP_COUNTS[dataset])]
    all_ids = list(labels)
    mode = args.cross_val
    rng = random.Random(42 if mode in ("fixed", "5-fold") else int(args.seed))
    train, val, test = [], [], []
    if mode in ("fixed", "mccv"):
        for group in groups:
            rng.shuffle(group)
            first, second = int(a * len(group)), int(b * len(group))
            train.extend(group[:first])
            val.extend(group[first:second])
            test.extend(group[second:])
    elif mode == "5-fold":
        fold = (args.seed - 41) % 5
        for group in groups:
            rng.shuffle(group)
            step = len(group) / 5
            val_fold = (fold + 1) % 5
            test.extend(group[int(fold * step):int((fold + 1) * step)])
            val.extend(group[int(val_fold * step):int((val_fold + 1) * step)])
        eligible = groups[0] + groups[1] if dataset == "Cognision-rsEEG" else all_ids
        train = set(eligible) - set(val) - set(test)
    elif mode == "loso":
        eligible = [sid for sid, label in labels.items()
                    if disease_label(label, args.classify_choice) is not None]
        if args.classify_choice == "ad_vs_hc" or dataset == "Cognision-rsEEG":
            eligible = sorted(eligible)
        # A held-out subject must have data in the requested evaluation condition.
        train_only = []
        if evaluation_ids is not None:
            train_only = [sid for sid in eligible if sid not in evaluation_ids]
            eligible = [sid for sid in eligible if sid in evaluation_ids]
        if len(eligible) < 3:
            raise ValueError("LOSO requires at least three eligible subjects for independent train/val/test")
        test = [eligible[(args.seed - 41) % len(eligible)]]
        remaining = [sid for sid in eligible if sid != test[0]]
        rng.shuffle(remaining)
        cut = int(0.8 * len(remaining))
        train, val = remaining[:cut] + train_only, remaining[cut:]
    else:
        raise ValueError(f"Unknown cross_val {mode!r}. Choose fixed, mccv, 5-fold, or loso.")
    return sorted(all_ids), sorted(train), sorted(val), sorted(test)


def get_id_list(args, label_path, a=0.6, b=0.8, *, dataset):
    return subject_splits(args, read_labels(label_path), dataset, a, b)
