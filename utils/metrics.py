"""Classification and subject-voting metrics shared by the supervised experiments."""
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


CONFUSION_MATRIX_KEY = "Confusion_Matrix"
UNDEFINED = -1.0     # Retain the per-fold convention used by existing experiments.


def _class_indices(values, num_classes):
    """Accept integer class labels, including integers stored in floating-point arrays."""
    values = np.asarray(values)
    if values.ndim != 1 or not values.size:
        raise ValueError("Expected a nonempty vector of class indices")
    if not np.isfinite(values).all() or np.any((values < 0) | (values >= num_classes)):
        raise ValueError(f"Class indices must be in [0, {num_classes})")
    indices = values.astype(np.intp, copy=False)
    if not np.array_equal(values, indices):
        raise ValueError("Class indices must be integers")
    return indices


def classification_metrics(predictions, true_labels, scores, num_classes,
                           compute_confusion_matrix=True, *, binary_positive=True):
    """Evaluate hard labels and a separate per-class ranking score matrix.

    With binary_positive=True, binary AUROC and AP evaluate class 1 (LEAD
    subject convention). False preserves the sample report's macro AP over
    both classes. Multiclass results are always macro one-vs-rest.
    """
    predicted = _class_indices(predictions, num_classes)
    truth = _class_indices(true_labels, num_classes)
    scores = np.asarray(scores)
    if predicted.shape != truth.shape or scores.shape != (len(truth), num_classes):
        raise ValueError("Prediction, label and score dimensions do not match")
    if not np.isfinite(scores).all():
        raise ValueError("Class scores contain NaN or infinity")

    cm = confusion_matrix(truth, predicted, labels=np.arange(num_classes))
    metrics = {"Accuracy": accuracy_score(truth, predicted)}
    present = np.unique(truth).size
    if present > 1:
        metrics["Precision"] = precision_score(truth, predicted, average="macro", zero_division=0)
        metrics["Sensitivity"] = recall_score(truth, predicted, average="macro", zero_division=0)
        true_counts = cm.sum(axis=1)
        predicted_counts = cm.sum(axis=0)
        observed = (true_counts + predicted_counts) > 0
        negatives = cm.sum() - true_counts
        true_negatives = negatives - (predicted_counts - cm.diagonal())
        metrics["Specificity"] = np.mean(true_negatives[observed] / negatives[observed])
        metrics["F1"] = f1_score(truth, predicted, average="macro", zero_division=0)
    else:
        metrics.update(Precision=UNDEFINED, Sensitivity=UNDEFINED, Specificity=UNDEFINED, F1=UNDEFINED)

    if present != num_classes or present < 2:
        metrics.update(AUROC=UNDEFINED, AUPRC=UNDEFINED)
    elif num_classes == 2 and binary_positive:
        metrics["AUROC"] = roc_auc_score(truth, scores[:, 1])
        metrics["AUPRC"] = average_precision_score(truth, scores[:, 1])
    else:
        indicator = np.eye(num_classes, dtype=bool)[truth]
        metrics["AUROC"] = roc_auc_score(indicator, scores, average="macro")
        metrics["AUPRC"] = average_precision_score(indicator, scores, average="macro")

    if compute_confusion_matrix:
        metrics[CONFUSION_MATRIX_KEY] = cm
    return metrics


def calculate_subject_level_metrics(predictions, true_labels, subject_ids, num_classes,
                                    compute_confusion_matrix=True):
    """One vote per window and one row per subject, within a single dataset."""
    predicted = _class_indices(predictions, num_classes)
    truth = _class_indices(true_labels, num_classes)
    subject_ids = np.asarray(subject_ids)
    if subject_ids.shape != truth.shape or predicted.shape != truth.shape:
        raise ValueError("Expected one ID, true label and predicted label per window")

    subjects, first, inverse = np.unique(subject_ids, return_index=True, return_inverse=True)
    subject_truth = truth[first]
    if np.any(truth != subject_truth[inverse]):
        raise ValueError("A subject has multiple true labels within the same dataset")

    counts = np.zeros((len(subjects), num_classes), dtype=np.int64)
    np.add.at(counts, (inverse, predicted), 1)
    fractions = counts / counts.sum(axis=1, keepdims=True)
    # Exactly tied votes go to the lowest class index, independent of loader order.
    winners = counts.argmax(axis=1)
    return classification_metrics(winners, subject_truth, fractions, num_classes, compute_confusion_matrix)


def _defined(values):
    values = np.asarray(values, dtype=float)
    return values[(values != UNDEFINED) & np.isfinite(values)]


def average_dataset_metrics(metrics_list):
    """Weight each dataset equally and omit undefined scalar metrics."""
    result = {}
    for key in metrics_list[0]:
        values = [metrics[key] for metrics in metrics_list]
        if key == CONFUSION_MATRIX_KEY:
            result[key] = np.mean(values, axis=0)
        else:
            valid = _defined(values)
            result[key] = valid.mean() if valid.size else UNDEFINED
    return result


def format_cm_mean_pm_std(mean_mat, std_mat, title="", indent="  ", digits=2):
    rows = [indent + "  ".join(f"{mean:.{digits}f}±{std:.{digits}f}" for mean, std in zip(means, stds))
            for means, stds in zip(mean_mat, std_mat)]
    return "\n".join(([title] if title else []) + rows)


def _confusion_summary(matrices):
    """Pooled row proportions and SD over runs where that true class occurs."""
    mats = np.stack(matrices).astype(float)
    totals = mats.sum(axis=2, keepdims=True)
    pooled = mats.sum(axis=0)
    pooled_totals = totals.sum(axis=0)
    mean = np.divide(pooled, pooled_totals, out=np.zeros_like(pooled), where=pooled_totals > 0)
    fractions = np.divide(mats, totals, out=np.zeros_like(mats), where=totals > 0)
    std = np.zeros_like(mean)
    for cls in range(mean.shape[0]):
        present = totals[:, cls, 0] > 0
        if present.any():
            std[cls] = fractions[present, cls, :].std(axis=0)
    return mean * 100, std * 100


def compute_avg_std(args, sample_val_metrics_dict_list, subject_val_metrics_dict_list,
                    sample_test_metrics_dict_list, subject_test_metrics_dict_list, total_params,
                    confusion_key=CONFUSION_MATRIX_KEY, cm_digits=2):
    """Append per-run summaries to the usual ADformer results.txt."""
    groups = [
        ("Sample-level", sample_val_metrics_dict_list, sample_test_metrics_dict_list),
        ("Subject-level", subject_val_metrics_dict_list, subject_test_metrics_dict_list),
    ]
    lines = []
    matrices = []
    for level, validation, testing in groups:
        lines.append(f"{level} results" + (" after majority voting:" if level == "Subject-level" else ":"))
        for split, runs in (("Validation", validation), ("Test", testing)):
            if not runs:
                raise ValueError(f"No {level} {split} results to summarize")
            fields = []
            for key in runs[0]:
                values = [run[key] for run in runs]
                if key == confusion_key:
                    matrices.append(format_cm_mean_pm_std(
                        *_confusion_summary(values), digits=cm_digits,
                        title=f"{level} Confusion Matrix ({split}) [pooled row %, per-run SD]",
                    ))
                    continue
                valid = _defined(values)
                if not valid.size:
                    fields.append(f"{key}: N/A")
                    continue
                coverage = f" ({valid.size}/{len(runs)} runs)" if valid.size < len(runs) else ""
                fields.append(f"{key}: {100 * valid.mean():.2f}+-{100 * valid.std():.2f}%{coverage}")
            lines.append(f"{split} results --- " + ", ".join(fields))
    report = "\n".join(lines + matrices)
    print(report)
    path = Path("results") / args.method / args.task_name / args.model / args.model_id / "results.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        if getattr(args, "is_training", 0) == 1:
            if "pretrain" in args.task_name:
                f.write(f"Pretraining Datasets: {args.pretraining_datasets}\n")
            f.write(f"Training Datasets: {args.training_datasets}\n")
        f.write(f"Test Datasets: {args.testing_datasets}\n")
        f.write(f"Model_id: {args.model_id}; Model: {args.model}; Total Params: {total_params}\n")
        f.write(f"Average and std of validation and testing results over {len(sample_val_metrics_dict_list)} runs\n")
        f.write(report + "\n\n")
