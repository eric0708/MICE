"""
Evaluation metrics for multi-label behavior classification.

Functions:
    print_label_distribution            - Log positive/negative counts per class
    compute_multiclass_confusion_matrix - Multi-class CM with "None" class
    compute_f1_per_class                - Per-class F1/precision/recall with "None" class augmentation

Note: compute_* functions extend the versions in mice_pipeline.py by adding an implicit
"None" class for frames with no active behavior label.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def print_label_distribution(y: np.ndarray, label_names: List[str], split_name: str) -> None:
    """Print the distribution of positive/negative samples per class."""
    num_samples = y.shape[0]
    num_classes = y.shape[1]
    print(f"\n[{split_name}] Label distribution (N={num_samples}):")
    for c in range(num_classes):
        name = label_names[c] if c < len(label_names) else f"class_{c}"
        pos = int((y[:, c] > 0.5).sum())
        neg = num_samples - pos
        ratio = pos / num_samples if num_samples > 0 else 0
        print(f"  {name:25s}: Pos={pos:5d} ({ratio*100:5.1f}%) | Neg={neg:5d} ({(1-ratio)*100:5.1f}%)")


def compute_multiclass_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str],
    save_path: Optional[Path] = None,
    title: str = "Confusion Matrix"
) -> np.ndarray:
    """
    Compute and optionally save a multiclass confusion matrix (Classes + None).

    Converts multi-label data to single-label by taking the argmax.
    If no class is active, it is assigned to 'None' (index = num_classes).

    Args:
        y_true: (N, num_classes) binary ground truth
        y_pred: (N, num_classes) binary predictions
    """
    num_classes = y_true.shape[1]

    # Convert active labels to indices:
    # 1. If sum > 0, take argmax (for binary rows, the lowest active index).
    # 2. If sum == 0, assign to 'None' class (index = num_classes).
    def to_indices(mat):
        has_label = mat.sum(axis=1) > 0
        indices = mat.argmax(axis=1)
        # Set indices where no label is present to num_classes
        indices[~has_label] = num_classes
        return indices

    true_indices = to_indices(y_true)
    pred_indices = to_indices(y_pred)

    # Calculate confusion matrix
    # Labels corresponding to indices 0..num_classes inclusive
    all_labels = list(range(num_classes + 1))
    cm = confusion_matrix(true_indices, pred_indices, labels=all_labels)

    class_names = label_names + ["None"]

    if save_path:
        plt.figure(figsize=(10, 8))

        # Normalize by row (True label)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)  # replace nans with 0 if row sum is 0

        sns.heatmap(
            cm_norm,
            annot=cm,  # Annotate with counts
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        plt.savefig(save_path, dpi=100)
        plt.close()

    return cm


def compute_f1_per_class(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str,
    label_names: List[str],
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Compute F1 scores and confusion matrix metrics per class.

    Automatically adds a 'None' class to track performance on frames with no active labels.

    Returns:
        Dict with F1 scores, TP, TN, FP, FN per class
    """
    # Append "None" class column
    # "None" is true if all other classes are 0
    none_true = (y_true.sum(axis=1) == 0).astype(np.float32)[:, None]
    none_pred = (y_pred.sum(axis=1) == 0).astype(np.float32)[:, None]

    y_true_aug = np.hstack([y_true, none_true])
    y_pred_aug = np.hstack([y_pred, none_pred])

    label_names_aug = label_names + ["None"]

    num_classes = y_true_aug.shape[1]
    f1s = []
    results = {"f1_per_class": {}, "confusion_per_class": {}}

    for c in range(num_classes):
        y_t = y_true_aug[:, c]
        y_p = y_pred_aug[:, c]

        # Compute confusion matrix elements
        tp = int(((y_t == 1) & (y_p == 1)).sum())
        tn = int(((y_t == 0) & (y_p == 0)).sum())
        fp = int(((y_t == 0) & (y_p == 1)).sum())
        fn = int(((y_t == 1) & (y_p == 0)).sum())

        # Compute precision, recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)

        name = label_names_aug[c] if c < len(label_names_aug) else f"class_{c}"
        results["f1_per_class"][name] = f1
        results["confusion_per_class"][name] = {
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "support": tp + fn,        # Total positive samples in ground truth
            "pred_positive": tp + fp,  # Total positive predictions
        }

    # Mean F1 only across original tasks (not None class)
    regular_f1s = f1s[:-1]
    mean_f1 = np.mean(regular_f1s) if regular_f1s else 0.0
    results["mean_f1"] = mean_f1
    results["none_f1"] = f1s[-1]

    if verbose:
        # Print summary line
        label_strs = []
        for i, f1 in enumerate(f1s):
            name = label_names_aug[i]
            label_strs.append(f"{name}={f1:.3f}")
        print(f"[{split_name}] F1 (Mean Task Only): {mean_f1:.3f} | " + ", ".join(label_strs))

        # Print detailed confusion matrix
        print(f"[{split_name}] Detailed metrics:")
        for c in range(num_classes):
            name = label_names_aug[c]
            cm = results["confusion_per_class"][name]
            print(f"  {name:25s}: TP={cm['TP']:4d} TN={cm['TN']:4d} FP={cm['FP']:4d} FN={cm['FN']:4d} | "
                  f"Prec={cm['precision']:.3f} Rec={cm['recall']:.3f} F1={cm['f1']:.3f} | "
                  f"Support={cm['support']:4d} Pred+={cm['pred_positive']:4d}")

    return results
