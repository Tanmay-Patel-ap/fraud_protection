import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ALL_FEATURES, CATEGORICAL_COLS, DATASET_PATHS, NUMERIC_COLS, PCA_COLS, RANDOM_STATE, TEST_SIZE


def empty_pca(n_rows: int) -> dict[str, np.ndarray]:
    return {col: np.zeros(n_rows, dtype=float) for col in PCA_COLS}


def map_credit_card(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = {
        "domain": "credit_card",
        "cat_1": "card",
        "cat_2": "card",
        "amount": np.log1p(np.clip(df["Amount"].to_numpy(dtype=float), 0.0, None)),
        "time_sec": np.log1p(np.clip(df["Time"].to_numpy(dtype=float), 0.0, None)),
        "age": np.zeros(len(df), dtype=float),
    }
    for col in PCA_COLS:
        data[col] = df[col].to_numpy(dtype=float)
    return pd.DataFrame(data)[ALL_FEATURES], df["Class"].astype(int).reset_index(drop=True)


def map_ecommerce(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    purchase_ts = pd.to_datetime(df["purchase_time"], errors="raise")
    signup_ts = pd.to_datetime(df["signup_time"], errors="raise")
    delta_sec = (purchase_ts - signup_ts).dt.total_seconds().to_numpy(dtype=float)
    data = {
        "domain": "ecommerce",
        "cat_1": df["source"].astype(str).to_numpy(),
        "cat_2": df["browser"].astype(str).to_numpy(),
        "amount": np.log1p(np.clip(df["purchase_value"].to_numpy(dtype=float), 0.0, None)),
        "time_sec": np.log1p(np.clip(delta_sec, 0.0, None)),
        "age": df["age"].to_numpy(dtype=float),
        **empty_pca(len(df)),
    }
    frame = pd.DataFrame(data)[ALL_FEATURES]
    frame["_order"] = purchase_ts.to_numpy()
    return frame, df["class"].astype(int).reset_index(drop=True)


def map_insurance(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = {
        "domain": "insurance",
        "cat_1": df["Fault"].astype(str).to_numpy(),
        "cat_2": df["BasePolicy"].astype(str).to_numpy(),
        "amount": np.log1p(np.clip(df["Deductible"].to_numpy(dtype=float), 0.0, None)),
        "time_sec": df["Year"].to_numpy(dtype=float),
        "age": df["Age"].to_numpy(dtype=float),
        **empty_pca(len(df)),
    }
    return pd.DataFrame(data)[ALL_FEATURES], df["FraudFound_P"].astype(int).reset_index(drop=True)


MAPPERS = {
    "credit_card": map_credit_card,
    "ecommerce": map_ecommerce,
    "insurance": map_insurance,
}


def split_domain(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if "_order" in X.columns:
        order = X["_order"].sort_values(kind="mergesort").index
        X_clean = X.drop(columns=["_order"])
        cutoff = int(len(order) * (1 - TEST_SIZE))
        train_idx, test_idx = order[:cutoff], order[cutoff:]
        return (
            X_clean.loc[train_idx].reset_index(drop=True),
            X_clean.loc[test_idx].reset_index(drop=True),
            y.loc[train_idx].reset_index(drop=True),
            y.loc[test_idx].reset_index(drop=True),
        )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def load_combined_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    train_xs, test_xs, train_ys, test_ys, domains = [], [], [], [], []
    for domain, path in DATASET_PATHS.items():
        if not path.exists():
            continue
        raw = pd.read_csv(path)
        X, y = MAPPERS[domain](raw)
        X_tr, X_te, y_tr, y_te = split_domain(X, y)
        train_xs.append(X_tr)
        test_xs.append(X_te)
        train_ys.append(y_tr)
        test_ys.append(y_te)
        domains.append(domain)
    if not domains:
        raise FileNotFoundError("No datasets found under data/.")
    return (
        pd.concat(train_xs, ignore_index=True),
        pd.concat(test_xs, ignore_index=True),
        pd.concat(train_ys, ignore_index=True),
        pd.concat(test_ys, ignore_index=True),
        domains,
    )


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler()), NUMERIC_COLS),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
