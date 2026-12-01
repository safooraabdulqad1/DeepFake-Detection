from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred_proba: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute Accuracy, Precision, Recall, F1, ROC AUC for binary classification.

    y_true: shape (N,) with {0, 1}
    y_pred_proba: shape (N,) with probabilities for the positive (FAKE) class
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba).astype(float)
    y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        # Happens if only one class present in y_true
        metrics["roc_auc"] = float("nan")

    return metrics


def aggregate_video_predictions(frame_probs: np.ndarray) -> Tuple[float, float]:
    """
    Aggregate per-frame fake probabilities into a single video score.

    Returns:
        mean_prob: mean fake probability across frames
        max_prob: maximum fake probability across frames
    """
    frame_probs = np.asarray(frame_probs).astype(float)
    if frame_probs.size == 0:
        return 0.0, 0.0
    return float(frame_probs.mean()), float(frame_probs.max())

