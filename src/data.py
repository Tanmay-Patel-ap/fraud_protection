from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import DOMAIN_CONFIGS, RANDOM_STATE, TEST_SIZE, DomainConfig


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series | None
    groups_test: pd.Series | None
    split_strategy: str
    feature_names: list[str]
    numeric_scale_features: list[str]
    numeric_passthrough_features: list[str]
    categorical_features: list[str]


def get_domain_config(
    domain: str,
    data_path: str | Path | None = None,
    target_col: str | None = None,
    positive_label: int | str = 1,
    ignore_labels: tuple[str, ...] = (),
    drop_cols: tuple[str, ...] = (),
    time_col: str | None = None,
    group_col: str | None = None,
    sample_rows: int | None = None,
) -> DomainConfig:
    if domain == "custom":
        if not data_path or not target_col:
            raise ValueError("Custom domain requires data_path and target_col.")
        return DomainConfig(
            name="custom",
            data_path=Path(data_path),
            target_col=target_col,
            positive_label=positive_label,
            ignore_labels=ignore_labels,
            drop_cols=drop_cols,
            time_col=time_col,
            group_col=group_col,
            sample_rows=sample_rows,
        )
    if domain not in DOMAIN_CONFIGS:
        available = ", ".join(sorted(DOMAIN_CONFIGS))
        raise ValueError(f"Unknown domain '{domain}'. Available: {available}, custom.")
    return DOMAIN_CONFIGS[domain]


def encode_target(series: pd.Series, positive_label: int | str) -> pd.Series:
    if isinstance(positive_label, str):
        encoded = (series.astype(str).str.strip() == positive_label.strip()).astype(int)
    else:
        encoded = (series == positive_label).astype(int)
    if encoded.nunique() < 2:
        raise ValueError(f"Target needs both classes for positive_label={positive_label!r}.")
    return encoded


def load_raw_dataframe(config: DomainConfig) -> pd.DataFrame:
    if not config.data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {config.data_path}")
    df = pd.read_csv(config.data_path)
    if config.target_col not in df.columns:
        raise ValueError(f"Target column '{config.target_col}' missing from {config.data_path}.")
    if config.ignore_labels:
        ignored = {str(label) for label in config.ignore_labels}
        df = df[~df[config.target_col].astype(str).isin(ignored)]
    df = df.dropna(subset=[config.target_col])
    if config.sample_rows and len(df) > config.sample_rows:
        y = encode_target(df[config.target_col], config.positive_label)
        df, _ = train_test_split(df, train_size=config.sample_rows, stratify=y, random_state=RANDOM_STATE)
    return df.reset_index(drop=True)


def resolve_feature_groups(
    df: pd.DataFrame,
    config: DomainConfig,
) -> tuple[list[str], list[str], list[str]]:
    explicit = (*config.numeric_scale_cols, *config.numeric_passthrough_cols, *config.categorical_cols)
    if explicit:
        missing = [col for col in explicit if col not in df.columns]
        if missing:
            raise ValueError(f"Missing configured feature columns: {missing}.")
        return list(config.numeric_scale_cols), list(config.numeric_passthrough_cols), list(config.categorical_cols)

    excluded = {config.target_col, *config.drop_cols}
    excluded.update(col for col in (config.time_col, config.group_col) if col)
    candidates = [col for col in df.columns if col not in excluded]
    if not candidates:
        raise ValueError("No feature columns left after exclusions.")
    numeric_scale = df[candidates].select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [col for col in candidates if col not in numeric_scale]
    return numeric_scale, [], categorical


def split_indices(
    df: pd.DataFrame,
    y: pd.Series,
    config: DomainConfig,
) -> tuple[pd.Index, pd.Index, str]:
    if config.time_col:
        if config.time_col not in df.columns:
            raise ValueError(f"Time column '{config.time_col}' missing.")
        order = df[config.time_col]
        if not pd.api.types.is_numeric_dtype(order):
            order = pd.to_datetime(order, errors="raise")
        sorted_idx = order.sort_values(kind="mergesort").index
        cutoff = int(len(sorted_idx) * (1 - TEST_SIZE))
        return sorted_idx[:cutoff], sorted_idx[cutoff:], "chronological"
    if config.group_col:
        if config.group_col not in df.columns:
            raise ValueError(f"Group column '{config.group_col}' missing.")
        splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        train_pos, test_pos = next(splitter.split(df, y, groups=df[config.group_col]))
        return df.index[train_pos], df.index[test_pos], "group"
    train_idx, test_idx = train_test_split(df.index, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    return train_idx, test_idx, "stratified"


def build_preprocessor(
    numeric_scale_features: list[str],
    numeric_passthrough_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    transformers = []
    if numeric_scale_features:
        transformers.append(
            ("scaled", make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), numeric_scale_features)
        )
    if numeric_passthrough_features:
        transformers.append(("passthrough", SimpleImputer(strategy="median"), numeric_passthrough_features))
    if categorical_features:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        transformers.append(
            ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), encoder), categorical_features)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def split_dataframe(df: pd.DataFrame, config: DomainConfig) -> DatasetSplit:
    y = encode_target(df[config.target_col], config.positive_label)
    numeric_scale, numeric_pass, categorical = resolve_feature_groups(df, config)
    features = numeric_scale + numeric_pass + categorical
    train_idx, test_idx, strategy = split_indices(df, y, config)
    groups_train = df.loc[train_idx, config.group_col].reset_index(drop=True) if config.group_col else None
    groups_test = df.loc[test_idx, config.group_col].reset_index(drop=True) if config.group_col else None
    return DatasetSplit(
        X_train=df.loc[train_idx, features].reset_index(drop=True),
        X_test=df.loc[test_idx, features].reset_index(drop=True),
        y_train=y.loc[train_idx].reset_index(drop=True),
        y_test=y.loc[test_idx].reset_index(drop=True),
        groups_train=groups_train,
        groups_test=groups_test,
        split_strategy=strategy,
        feature_names=features,
        numeric_scale_features=numeric_scale,
        numeric_passthrough_features=numeric_pass,
        categorical_features=categorical,
    )


def load_and_split(domain_or_config: str | DomainConfig = "credit_card") -> DatasetSplit:
    config = get_domain_config(domain_or_config) if isinstance(domain_or_config, str) else domain_or_config
    return split_dataframe(load_raw_dataframe(config), config)
