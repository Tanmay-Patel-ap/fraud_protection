import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    MODEL_VERSION,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    TEXT_DATASET_PATHS,
    TEXT_MAX_FEATURES,
    TEXT_METRICS_PATH,
    TEXT_MODEL_PATH,
    TEXT_SVD_COMPONENTS,
)
from src.metrics import compute_metrics, pick_threshold
from src.model import AdaGradMLP, AdaGradSoftmax

SOURCE_TYPE_NAMES = {
    "sms": "sms_scam",
    "email": "email_phishing",
}


def load_sms_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    cols = {col.lower(): col for col in df.columns}
    label_col = cols.get("v1") or cols.get("label")
    text_col = cols.get("v2") or cols.get("message") or cols.get("text")
    if not label_col or not text_col:
        raise ValueError(f"Unrecognized SMS CSV columns in {path}: {list(df.columns)}")
    out = pd.DataFrame(
        {
            "source": "sms",
            "text": df[text_col].astype(str).str.strip(),
            "label": df[label_col].astype(str).str.strip().str.lower().isin({"spam", "scam", "fraud", "1"}).astype(int),
        }
    )
    return out[out["text"].str.len() > 0].reset_index(drop=True)


def load_email_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    cols = {col.lower(): col for col in df.columns}
    text_col = cols.get("email text") or cols.get("text") or cols.get("body")
    label_col = cols.get("email type") or cols.get("label")
    if not text_col or not label_col:
        raise ValueError(f"Unrecognized email CSV columns in {path}: {list(df.columns)}")
    out = pd.DataFrame(
        {
            "source": "email",
            "text": df[text_col].fillna("").astype(str).str.strip(),
            "label": df[label_col].astype(str).str.lower().str.contains("phish|spam|scam|fraud|^1$").astype(int),
        }
    )
    return out[out["text"].str.len() > 0].reset_index(drop=True)


TEXT_LOADERS = {"sms": load_sms_csv, "email": load_email_csv}


def load_text_datasets() -> tuple[pd.DataFrame, list[str]]:
    frames, sources = [], []
    for name, path in TEXT_DATASET_PATHS.items():
        if path.exists():
            frames.append(TEXT_LOADERS[name](path))
            sources.append(name)
    if not frames:
        raise FileNotFoundError("No text datasets found under data/messages/.")
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"]).reset_index(drop=True), sources


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(max_features=TEXT_MAX_FEATURES, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")


def make_svd(n_features: int) -> TruncatedSVD:
    return TruncatedSVD(n_components=min(TEXT_SVD_COMPONENTS, max(2, n_features - 1)), random_state=RANDOM_STATE)


def compute_oof_probs(texts: pd.Series, y: np.ndarray) -> np.ndarray:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in cv.split(texts, y):
        vec = make_vectorizer()
        tfidf_tr = vec.fit_transform(texts.iloc[tr_idx])
        tfidf_va = vec.transform(texts.iloc[va_idx])
        svd = make_svd(tfidf_tr.shape[1])
        X_tr = svd.fit_transform(tfidf_tr)
        X_va = svd.transform(tfidf_va)
        clf = AdaGradMLP(hidden=32, lr=0.05, l2=1e-4, epochs=20, batch_size=256, random_state=RANDOM_STATE).fit(X_tr, y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_va)[:, 1]
    return oof


def train_text_model() -> dict:
    df, sources = load_text_datasets()
    X_train, X_test, y_train, y_test, src_train, src_test = train_test_split(
        df["text"],
        df["label"].to_numpy(dtype=int),
        df["source"].to_numpy(),
        test_size=TEST_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )
    print(f"Text train: {len(X_train)} | test: {len(X_test)} | sources: {sources}")

    oof_probs = compute_oof_probs(X_train.reset_index(drop=True), y_train)
    threshold = pick_threshold(y_train, oof_probs)

    vectorizer = make_vectorizer()
    tfidf_train = vectorizer.fit_transform(X_train)
    tfidf_test = vectorizer.transform(X_test)
    svd = make_svd(tfidf_train.shape[1])
    Xt_train = svd.fit_transform(tfidf_train)
    Xt_test = svd.transform(tfidf_test)
    explained_var = float(np.sum(svd.explained_variance_ratio_))
    print(f"TruncatedSVD: {tfidf_train.shape[1]} -> {Xt_train.shape[1]} dims ({explained_var:.2%} variance)")

    model = AdaGradMLP(hidden=32, lr=0.05, l2=1e-4, epochs=20, batch_size=256, random_state=RANDOM_STATE).fit(Xt_train, y_train, verbose=True)
    test_probs = model.predict_proba(Xt_test)[:, 1]

    type_classes = [SOURCE_TYPE_NAMES[s] for s in sources]
    type_model, type_accuracy = None, None
    if len(type_classes) >= 2:
        fraud_tr, fraud_te = y_train == 1, y_test == 1
        class_to_idx = {s: idx for idx, s in enumerate(sources)}
        y_type_tr = np.array([class_to_idx[s] for s in src_train[fraud_tr]])
        y_type_te = np.array([class_to_idx[s] for s in src_test[fraud_te]])
        type_model = AdaGradSoftmax(lr=0.2, epochs=25, batch_size=256, random_state=RANDOM_STATE).fit(Xt_train[fraud_tr], y_type_tr)
        type_pred = np.argmax(type_model.predict_proba(Xt_test[fraud_te]), axis=1)
        type_accuracy = round(float(accuracy_score(y_type_te, type_pred)), 5)
        print(f"Fraud-type classifier ({type_classes}) test accuracy: {type_accuracy:.4f}")

    metrics = {"overall": compute_metrics(y_test, test_probs, threshold)}
    for source in sources:
        mask = src_test == source
        if np.unique(y_test[mask]).size == 2:
            metrics[source] = compute_metrics(y_test[mask], test_probs[mask], threshold)

    print(f"\nText OOF threshold: {threshold:.4f}")
    for scope, m in metrics.items():
        print(f"  {scope:<8} AUPRC={m['auprc']:.4f} ROC-AUC={m['roc_auc']:.4f} Prec={m['precision']:.4f} Rec={m['recall']:.4f} F1={m['f1']:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "svd": svd,
            "svd_variance": round(explained_var, 5),
            "model": model,
            "type_model": type_model,
            "type_classes": type_classes,
            "type_accuracy": type_accuracy,
            "threshold": round(float(threshold), 6),
            "sources": sources,
            "version": MODEL_VERSION,
            "algorithm": f"TF-IDF -> SVD({Xt_train.shape[1]}) -> AdaGradMLP (32 ReLU)",
            "metrics": metrics,
        },
        TEXT_MODEL_PATH,
    )
    TEXT_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved text fraud model to {TEXT_MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    train_text_model()
