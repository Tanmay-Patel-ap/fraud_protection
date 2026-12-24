import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    MODELS_DIR,
    NUMERIC_COLS,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.data import build_preprocessor, load_combined_splits
from src.metrics import compute_metrics, pick_threshold
from src.model import AdaGradMLP, AdaGradSoftmax

DOMAIN_TYPE_NAMES = {
    "credit_card": "credit_card_fraud",
    "ecommerce": "ecommerce_fraud",
    "insurance": "insurance_fraud",
}


def compute_oof_probs(X_train: pd.DataFrame, y_train: np.ndarray) -> np.ndarray:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y_train), dtype=np.float64)
    for train_idx, val_idx in cv.split(X_train, y_train):
        prep = build_preprocessor()
        Xt_tr = prep.fit_transform(X_train.iloc[train_idx])
        Xt_va = prep.transform(X_train.iloc[val_idx])
        clf = AdaGradMLP(random_state=RANDOM_STATE).fit(Xt_tr, y_train[train_idx])
        oof[val_idx] = clf.predict_proba(Xt_va)[:, 1]
    return oof


def train_domain_type_classifier(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    domains: list[str],
) -> tuple[ColumnTransformer | None, AdaGradSoftmax | None, list[str], float | None]:
    if len(domains) < 2:
        return None, None, [DOMAIN_TYPE_NAMES[d] for d in domains], None
    type_prep = ColumnTransformer(
        transformers=[
            ("num", make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler()), NUMERIC_COLS),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ["cat_1", "cat_2"]),
        ],
        remainder="drop",
    )
    class_to_idx = {d: i for i, d in enumerate(domains)}
    y_type_tr = np.array([class_to_idx[d] for d in X_train["domain"]])
    y_type_te = np.array([class_to_idx[d] for d in X_test["domain"]])
    Xt_tr = type_prep.fit_transform(X_train.drop(columns=["domain"]))
    Xt_te = type_prep.transform(X_test.drop(columns=["domain"]))
    type_model = AdaGradSoftmax(lr=0.2, epochs=12, batch_size=2048, random_state=RANDOM_STATE).fit(Xt_tr, y_type_tr)
    preds = np.argmax(type_model.predict_proba(Xt_te), axis=1)
    acc = round(float(accuracy_score(y_type_te, preds)), 5)
    type_classes = [DOMAIN_TYPE_NAMES[d] for d in domains]
    print(f"Tabular fraud-type classifier ({type_classes}) accuracy: {acc:.4f}")
    return type_prep, type_model, type_classes, acc


def print_table(rows: dict[str, dict]) -> None:
    header = (
        f"{'Scope':<14} {'AUPRC':>8} {'ROC-AUC':>8} {'Prec':>8} "
        f"{'Recall':>8} {'F1':>8} {'Thresh':>7} {'TP':>6} {'FP':>6} {'FN':>6}"
    )
    print("\n" + header)
    print("-" * len(header))
    for scope, m in rows.items():
        cm = m["confusion_matrix"]
        print(
            f"{scope:<14} {m['auprc']:>8.4f} {m['roc_auc']:>8.4f} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} "
            f"{m['threshold']:>7.3f} {cm['tp']:>6d} {cm['fp']:>6d} {cm['fn']:>6d}"
        )


def train() -> dict:
    X_train, X_test, y_train, y_test, domains = load_combined_splits()
    y_train_arr = y_train.to_numpy(dtype=int)
    y_test_arr = y_test.to_numpy(dtype=int)
    print(f"Combined train: {len(X_train)} rows | test: {len(X_test)} rows | domains: {domains}")

    oof_probs = compute_oof_probs(X_train, y_train_arr)
    default_threshold = pick_threshold(y_train_arr, oof_probs)
    domain_thresholds = {
        domain: round(pick_threshold(y_train_arr[(X_train["domain"] == domain).to_numpy()], oof_probs[(X_train["domain"] == domain).to_numpy()]), 6)
        for domain in domains
    }

    preprocessor = build_preprocessor()
    Xt_train = preprocessor.fit_transform(X_train)
    Xt_test = preprocessor.transform(X_test)
    model = AdaGradMLP(random_state=RANDOM_STATE).fit(Xt_train, y_train_arr, verbose=True)
    test_probs = model.predict_proba(Xt_test)[:, 1]
    type_prep, type_model, type_classes, type_acc = train_domain_type_classifier(X_train, X_test, domains)

    test_thresholds = np.array([domain_thresholds.get(d, default_threshold) for d in X_test["domain"]])
    overall_preds = (test_probs >= test_thresholds).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test_arr, overall_preds, labels=[0, 1]).ravel()
    metrics = {
        "overall": {
            "auprc": round(float(average_precision_score(y_test_arr, test_probs)), 5),
            "roc_auc": round(float(roc_auc_score(y_test_arr, test_probs)), 5),
            "precision": round(float(precision_score(y_test_arr, overall_preds, zero_division=0)), 5),
            "recall": round(float(recall_score(y_test_arr, overall_preds, zero_division=0)), 5),
            "f1": round(float(f1_score(y_test_arr, overall_preds, zero_division=0)), 5),
            "threshold": round(float(default_threshold), 5),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
    }
    for domain in domains:
        mask = (X_test["domain"] == domain).to_numpy()
        metrics[domain] = compute_metrics(y_test_arr[mask], test_probs[mask], domain_thresholds[domain])

    print(f"\nPer-domain OOF thresholds: {domain_thresholds}")
    print_table(metrics)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": model,
            "type_preprocessor": type_prep,
            "type_model": type_model,
            "type_classes": type_classes,
            "type_accuracy": type_acc,
            "threshold": round(float(default_threshold), 6),
            "thresholds": domain_thresholds,
            "features": ALL_FEATURES,
            "domains": domains,
            "version": MODEL_VERSION,
            "algorithm": "AdaGradMLP (scratch, 32 ReLU)",
            "metrics": metrics,
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved combined model to {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    train()
