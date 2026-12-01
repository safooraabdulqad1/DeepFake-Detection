import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot confusion-matrix metrics and evaluation results."
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        required=True,
        help="Path to CSV containing y_true and score columns.",
    )
    parser.add_argument(
        "--y_true_col",
        type=str,
        default="y_true",
        help="Ground-truth label column (0/1 or REAL/FAKE).",
    )
    parser.add_argument(
        "--score_col",
        type=str,
        default="score",
        help="Predicted fake probability score column (0.0-1.0).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold for confusion matrix.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation_results",
        help="Directory to save metrics JSON and plots.",
    )
    parser.add_argument(
        "--title_prefix",
        type=str,
        default="Model Evaluation",
        help="Title prefix used in generated plots.",
    )
    return parser.parse_args()


def _normalize_label(value: object) -> int:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(round(float(value)))
    text = str(value).strip().upper()
    if text in {"1", "FAKE", "POSITIVE", "TRUE"}:
        return 1
    if text in {"0", "REAL", "NEGATIVE", "FALSE"}:
        return 0
    raise ValueError(f"Unsupported label value: {value}")


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return float("nan")


def compute_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> Tuple[Dict[str, float], np.ndarray]:
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
        "roc_auc": _safe_roc_auc(y_true, y_score),
        "avg_precision": float(average_precision_score(y_true, y_score)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    return metrics, cm


def plot_confusion_matrix(cm: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1], labels=["REAL (0)", "FAKE (1)"])
    ax.set_yticks([0, 1], labels=["REAL (0)", "FAKE (1)"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc_val = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, linewidth=2, label=f"ROC AUC = {auc_val:.4f}")
    except ValueError:
        ax.text(0.5, 0.5, "ROC unavailable (single-class ground truth)", ha="center")

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pr_curve(y_true: np.ndarray, y_score: np.ndarray, out_path: Path, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, linewidth=2, label=f"AP = {ap:.4f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_metric_bars(metrics: Dict[str, float], out_path: Path, title: str) -> None:
    keys = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "roc_auc",
        "avg_precision",
    ]
    values = [metrics[k] for k in keys]
    clean_values = [0.0 if np.isnan(v) else float(v) for v in values]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(keys, clean_values)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    for i, v in enumerate(values):
        label = "nan" if np.isnan(v) else f"{v:.3f}"
        ax.text(i, clean_values[i] + 0.02, label, ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    csv_path = Path(args.input_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if args.y_true_col not in df.columns:
        raise KeyError(f"Missing y_true column: {args.y_true_col}")
    if args.score_col not in df.columns:
        raise KeyError(f"Missing score column: {args.score_col}")

    y_true = df[args.y_true_col].map(_normalize_label).to_numpy(dtype=int)
    y_score = df[args.score_col].to_numpy(dtype=float)
    if np.any((y_score < 0.0) | (y_score > 1.0)):
        raise ValueError("score column must be in [0, 1].")

    metrics, cm = compute_metrics(y_true, y_score, args.threshold)

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_confusion_matrix(
        cm=cm,
        out_path=out_dir / "confusion_matrix.png",
        title=f"{args.title_prefix} - Confusion Matrix",
    )
    plot_roc_curve(
        y_true=y_true,
        y_score=y_score,
        out_path=out_dir / "roc_curve.png",
        title=f"{args.title_prefix} - ROC Curve",
    )
    plot_pr_curve(
        y_true=y_true,
        y_score=y_score,
        out_path=out_dir / "pr_curve.png",
        title=f"{args.title_prefix} - Precision-Recall Curve",
    )
    plot_metric_bars(
        metrics=metrics,
        out_path=out_dir / "metric_summary.png",
        title=f"{args.title_prefix} - Metric Summary",
    )

    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved plots to: {out_dir}")


if __name__ == "__main__":
    main()
