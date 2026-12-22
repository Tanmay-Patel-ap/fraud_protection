import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import REPORTS_DIR

matplotlib.use("Agg")


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int | dict[str, int]]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auprc": round(float(average_precision_score(y_true, y_prob)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "threshold": round(float(threshold), 5),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def print_results_table(results: list[dict], domain: str) -> None:
    print(f"\nBaseline results ({domain}) sorted by AUPRC:")
    header = f"{'Model':<16} {'AUPRC':>8} {'ROC-AUC':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'TP':>6} {'FP':>6} {'FN':>6}"
    print(header)
    print("-" * len(header))
    for row in results:
        cm = row["confusion_matrix"]
        print(
            f"{row['model']:<16} "
            f"{row['auprc']:>8.4f} "
            f"{row['roc_auc']:>8.4f} "
            f"{row['precision']:>8.4f} "
            f"{row['recall']:>8.4f} "
            f"{row['f1']:>8.4f} "
            f"{cm['tp']:>6d} "
            f"{cm['fp']:>6d} "
            f"{cm['fn']:>6d}"
        )


def save_results(results: list[dict], domain: str) -> Path:
    output_dir = REPORTS_DIR / domain
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "baseline_metrics.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return path


def save_pr_curves(
    curves: dict[str, tuple[np.ndarray, float]],
    y_test: np.ndarray,
    domain: str,
) -> Path:
    output_dir = REPORTS_DIR / domain
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (y_prob, auprc) in curves.items():
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ax.plot(recall, precision, label=f"{name} (AUPRC={auprc:.4f})")
    baseline_rate = float(np.mean(y_test))
    ax.axhline(baseline_rate, linestyle="--", color="gray", label=f"No-skill ({baseline_rate:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves — {domain}")
    ax.legend(loc="best")
    fig.tight_layout()
    path = output_dir / "pr_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
