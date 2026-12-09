"""Unified evaluation metrics, per-class reports, and confusion matrices."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import CIFAR10_CLASSES


def compute_metrics(
    model_name: str,
    feature_set: str,
    y_true,
    y_pred,
    train_time: float,
    infer_time: float,
):
    """Compute overall, macro/weighted, per-class metrics, and confusion matrix."""
    acc = accuracy_score(y_true, y_pred)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    _, _, f1_wgt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    summary = {
        "model": model_name,
        "features": feature_set,
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(p_mac), 4),
        "macro_recall": round(float(r_mac), 4),
        "macro_f1": round(float(f1_mac), 4),
        "weighted_f1": round(float(f1_wgt), 4),
        "train_time_s": round(float(train_time), 2),
        "infer_ms_per_1k": round(float((infer_time / len(y_true)) * 1000 * 1000), 2),
    }

    per_class = classification_report(
        y_true, y_pred, target_names=CIFAR10_CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    return summary, pd.DataFrame(per_class).T, cm
