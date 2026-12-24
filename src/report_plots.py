import json

import joblib
import matplotlib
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
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import MODEL_PATH, RANDOM_STATE, REPORTS_DIR, TEST_SIZE, TEXT_MODEL_PATH
from src.data import build_preprocessor, load_combined_splits
from src.model import AdaGradMLP
from src.text_train import load_text_datasets, make_svd, make_vectorizer

matplotlib.use("Agg")

METRIC_KEYS = ("accuracy", "auprc", "roc_auc", "precision", "recall", "f1")


def fold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def summarize_folds(folds: list[dict[str, float]]) -> dict[str, dict[str, float | list[float]]]:
    summary: dict[str, dict[str, float | list[float]]] = {}
    for key in METRIC_KEYS:
        vals = [f[key] for f in folds]
        summary[key] = {
            "mean": round(float(np.mean(vals)), 5),
            "std": round(float(np.std(vals)), 5),
            "folds": [round(float(v), 5) for v in vals],
        }
    return summary


def run_tabular_cv(n_splits: int = 5) -> dict:
    X_train, X_test, y_train, y_test, _ = load_combined_splits()
    X_all = np.arange(len(y_train) + len(y_test))
    full_X = pd.concat([X_train, X_test], ignore_index=True)
    full_y = np.concatenate([y_train.to_numpy(dtype=int), y_test.to_numpy(dtype=int)])
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    folds = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_all, full_y), start=1):
        prep = build_preprocessor()
        Xt_tr = prep.fit_transform(full_X.iloc[tr_idx])
        Xt_va = prep.transform(full_X.iloc[va_idx])
        clf = AdaGradMLP(hidden=32, lr=0.05, l2=1e-4, epochs=12, batch_size=4096, random_state=RANDOM_STATE)
        clf.fit(Xt_tr, full_y[tr_idx])
        probs = clf.predict_proba(Xt_va)[:, 1]
        score = fold_metrics(full_y[va_idx], probs, threshold=0.5)
        folds.append(score)
        print(f"Tabular fold {fold_idx}/{n_splits}: acc={score['accuracy']:.4f} auprc={score['auprc']:.4f} roc={score['roc_auc']:.4f}")
    return summarize_folds(folds)


def run_text_cv(n_splits: int = 5) -> dict:
    df, _ = load_text_datasets()
    texts = df["text"]
    y = df["label"].to_numpy(dtype=int)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    folds = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(texts, y), start=1):
        vec = make_vectorizer()
        tfidf_tr = vec.fit_transform(texts.iloc[tr_idx])
        tfidf_va = vec.transform(texts.iloc[va_idx])
        svd = make_svd(tfidf_tr.shape[1])
        X_tr = svd.fit_transform(tfidf_tr)
        X_va = svd.transform(tfidf_va)
        clf = AdaGradMLP(hidden=32, lr=0.05, l2=1e-4, epochs=12, batch_size=256, random_state=RANDOM_STATE)
        clf.fit(X_tr, y[tr_idx])
        probs = clf.predict_proba(X_va)[:, 1]
        score = fold_metrics(y[va_idx], probs, threshold=0.5)
        folds.append(score)
        print(f"Text fold {fold_idx}/{n_splits}: acc={score['accuracy']:.4f} auprc={score['auprc']:.4f} roc={score['roc_auc']:.4f}")
    return summarize_folds(folds)


def plot_cv_summary(tabular_cv: dict, text_cv: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(METRIC_KEYS))
    width = 0.36
    tab_means = [tabular_cv[k]["mean"] for k in METRIC_KEYS]
    tab_stds = [tabular_cv[k]["std"] for k in METRIC_KEYS]
    txt_means = [text_cv[k]["mean"] for k in METRIC_KEYS]
    txt_stds = [text_cv[k]["std"] for k in METRIC_KEYS]

    axes[0].bar(x - width / 2, txt_means, width, yerr=txt_stds, capsize=3, label="Text (SMS + Email)", color="steelblue")
    axes[0].bar(x + width / 2, tab_means, width, yerr=tab_stds, capsize=3, label="Tabular (3 domains)", color="darkorange")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([k.upper() for k in METRIC_KEYS], rotation=20)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("5-Fold Average Metrics (mean +/- std)")
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    fold_nums = np.arange(1, len(text_cv["accuracy"]["folds"]) + 1)
    axes[1].plot(fold_nums, text_cv["accuracy"]["folds"], marker="o", color="steelblue", label=f"Text Acc (avg={text_cv['accuracy']['mean']:.4f})")
    axes[1].plot(fold_nums, tabular_cv["accuracy"]["folds"], marker="s", color="darkorange", label=f"Tabular Acc (avg={tabular_cv['accuracy']['mean']:.4f})")
    axes[1].set_xticks(fold_nums)
    axes[1].set_ylim(0.5, 1.02)
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Across 5 Test Folds")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="both", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cv_accuracy_metrics.png", dpi=150)
    plt.close(fig)


def plot_curves_and_cms() -> None:
    tabular = joblib.load(MODEL_PATH)
    text_art = joblib.load(TEXT_MODEL_PATH)

    _, X_tab_test, _, y_tab_test, domains = load_combined_splits()
    y_tab = y_tab_test.to_numpy(dtype=int)
    p_tab = tabular["model"].predict_proba(tabular["preprocessor"].transform(X_tab_test))[:, 1]

    df, _ = load_text_datasets()
    _, X_txt_test, _, y_txt_test = train_test_split(
        df["text"],
        df["label"].to_numpy(dtype=int),
        test_size=TEST_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )
    tfidf_test = text_art["vectorizer"].transform(X_txt_test)
    p_txt = text_art["model"].predict_proba(text_art["svd"].transform(tfidf_test))[:, 1]

    curve_series = [("text_overall", y_txt_test, p_txt), ("tabular_overall", y_tab, p_tab)]
    for domain in domains:
        mask = (X_tab_test["domain"] == domain).to_numpy()
        curve_series.append((domain, y_tab[mask], p_tab[mask]))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, yt, yp in curve_series:
        fpr, tpr, _ = roc_curve(yt, yp)
        prec, rec, _ = precision_recall_curve(yt, yp)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(yt, yp):.3f})")
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(yt, yp):.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    cm_entries = [("Text (SMS + Email)", y_txt_test, p_txt, float(text_art["threshold"]))]
    for domain in domains:
        mask = (X_tab_test["domain"] == domain).to_numpy()
        cm_entries.append((domain, y_tab[mask], p_tab[mask], float(tabular["thresholds"][domain])))

    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    for ax, (title, yt, yp, thresh) in zip(axes.ravel(), cm_entries):
        cm = confusion_matrix(yt, (yp >= thresh).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Safe", "Pred Fraud"])
        ax.set_yticklabels(["True Safe", "True Fraud"])
        ax.set_title(f"{title} (t={thresh:.3f})")
        limit = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                color = "white" if cm[r, c] > limit else "black"
                ax.text(c, r, f"{cm[r, c]}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    text_cv = run_text_cv(n_splits=5)
    tabular_cv = run_tabular_cv(n_splits=5)
    summary = {"text_5fold_cv": text_cv, "tabular_5fold_cv": tabular_cv}
    (REPORTS_DIR / "cv_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_cv_summary(tabular_cv, text_cv)
    plot_curves_and_cms()
    print("\nSaved reports:")
    for name in ("cv_metrics.json", "cv_accuracy_metrics.png", "roc_pr_curves.png", "confusion_matrices.png"):
        print(f"  {REPORTS_DIR / name}")


if __name__ == "__main__":
    main()
