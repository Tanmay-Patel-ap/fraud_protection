import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import REPORTS_DIR, DomainConfig
from src.data import DatasetSplit, get_domain_config, load_raw_dataframe, split_dataframe

matplotlib.use("Agg")
sns.set_theme(style="whitegrid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA for a fraud detection domain.")
    parser.add_argument("--domain", default="credit_card")
    parser.add_argument("--data")
    parser.add_argument("--target")
    parser.add_argument("--positive-label", default="1")
    parser.add_argument("--ignore-labels", nargs="*", default=[])
    parser.add_argument("--drop-cols", nargs="*", default=[])
    parser.add_argument("--time-col")
    parser.add_argument("--group-col")
    parser.add_argument("--sample-rows", type=int)
    return parser.parse_args()


def parse_label(raw: str) -> int | str:
    return int(raw) if raw.lstrip("-").isdigit() else raw


def print_summary(config: DomainConfig, raw_df: pd.DataFrame, split: DatasetSplit) -> None:
    total = len(split.y_train) + len(split.y_test)
    fraud_total = int(split.y_train.sum() + split.y_test.sum())
    print(f"Domain: {config.name}")
    print(f"Source: {config.data_path}")
    print(f"Rows: {total} | Columns: {raw_df.shape[1]} | Duplicates: {int(raw_df.duplicated().sum())}")
    print(f"Class balance: {fraud_total}/{total} fraud ({fraud_total / total:.4%})")
    print(f"Split strategy: {split.split_strategy}")
    print(f"Train: {len(split.y_train)} rows ({split.y_train.mean():.4%} fraud)")
    print(f"Test:  {len(split.y_test)} rows ({split.y_test.mean():.4%} fraud)")
    print(
        f"Features: {len(split.feature_names)} "
        f"(scaled={len(split.numeric_scale_features)}, "
        f"passthrough={len(split.numeric_passthrough_features)}, "
        f"categorical={len(split.categorical_features)})"
    )
    missing = raw_df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print(f"Missing columns: {len(missing)}")
    if not missing.empty:
        print(missing.head(10).to_string())
    if split.numeric_scale_features:
        print("\nNumeric scaled summary:")
        print(split.X_train[split.numeric_scale_features].describe().round(3).to_string())
    if split.categorical_features:
        print("\nCategorical cardinality:")
        for col in split.categorical_features[:10]:
            print(f"  {col}: {split.X_train[col].nunique(dropna=True)} unique")


def save_class_balance_plot(y: pd.Series, output_dir: Path) -> None:
    counts = y.value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Legit (0)", "Fraud (1)"], [counts.get(0, 0), counts.get(1, 0)], color=["steelblue", "crimson"])
    ax.set_title("Class Distribution")
    ax.set_ylabel("Count")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(output_dir / "class_balance.png", dpi=150)
    plt.close(fig)


def save_numeric_distributions_plot(split: DatasetSplit, output_dir: Path) -> None:
    cols = split.numeric_scale_features[:4]
    if not cols:
        return
    plot_df = split.X_train[cols].assign(label=split.y_train.map({0: "Legit", 1: "Fraud"}))
    fig, axes = plt.subplots(1, len(cols), figsize=(4.5 * len(cols), 4))
    axes_list = [axes] if len(cols) == 1 else list(axes)
    for ax, col in zip(axes_list, cols):
        sns.boxplot(data=plot_df, x="label", y=col, ax=ax, showfliers=False)
        ax.set_title(col)
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(output_dir / "numeric_distributions.png", dpi=150)
    plt.close(fig)


def save_missing_plot(raw_df: pd.DataFrame, output_dir: Path) -> None:
    missing = raw_df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False).head(15)
    if missing.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    missing.plot(kind="barh", ax=ax, color="darkorange")
    ax.invert_yaxis()
    ax.set_title("Top Columns with Missing Values")
    ax.set_xlabel("Missing Count")
    fig.tight_layout()
    fig.savefig(output_dir / "missing_values.png", dpi=150)
    plt.close(fig)


def run_eda(config: DomainConfig) -> None:
    raw_df = load_raw_dataframe(config)
    split = split_dataframe(raw_df, config)
    output_dir = REPORTS_DIR / config.name
    output_dir.mkdir(parents=True, exist_ok=True)
    print_summary(config, raw_df, split)
    save_class_balance_plot(pd.concat([split.y_train, split.y_test], ignore_index=True), output_dir)
    save_numeric_distributions_plot(split, output_dir)
    save_missing_plot(raw_df, output_dir)
    print(f"\nSaved plots to {output_dir}")


def main() -> None:
    args = parse_args()
    config = get_domain_config(
        domain=args.domain,
        data_path=args.data,
        target_col=args.target,
        positive_label=parse_label(args.positive_label),
        ignore_labels=tuple(args.ignore_labels),
        drop_cols=tuple(args.drop_cols),
        time_col=args.time_col,
        group_col=args.group_col,
        sample_rows=args.sample_rows,
    )
    run_eda(config)


if __name__ == "__main__":
    main()
