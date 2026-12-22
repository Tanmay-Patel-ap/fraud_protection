import argparse

import numpy as np
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import RANDOM_STATE, DomainConfig
from src.data import DatasetSplit, build_preprocessor, get_domain_config, load_and_split
from src.evaluate import compute_metrics, print_results_table, save_pr_curves, save_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline fraud detection models.")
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


def class_weight_ratio(y_train: np.ndarray) -> float:
    positives = int(np.sum(y_train == 1))
    negatives = int(np.sum(y_train == 0))
    return negatives / max(positives, 1)


def make_xgb(scale_pos_weight: float = 1.0) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def build_candidates(split: DatasetSplit) -> dict[str, Pipeline]:
    def prep():
        return build_preprocessor(
            split.numeric_scale_features,
            split.numeric_passthrough_features,
            split.categorical_features,
        )

    is_numeric_only = len(split.categorical_features) == 0
    sampler_name = "smote" if is_numeric_only else "ros"

    def make_sampler():
        return (
            SMOTE(random_state=RANDOM_STATE)
            if is_numeric_only
            else RandomOverSampler(random_state=RANDOM_STATE)
        )

    ratio = class_weight_ratio(split.y_train.to_numpy())

    return {
        f"logreg_{sampler_name}": Pipeline(
            [
                ("preprocess", prep()),
                ("resample", make_sampler()),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "rf_balanced": Pipeline(
            [
                ("preprocess", prep()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "xgb_weighted": Pipeline(
            [
                ("preprocess", prep()),
                ("model", make_xgb(scale_pos_weight=ratio)),
            ]
        ),
        f"xgb_{sampler_name}": Pipeline(
            [
                ("preprocess", prep()),
                ("resample", make_sampler()),
                ("model", make_xgb(scale_pos_weight=1.0)),
            ]
        ),
    }


def evaluate_candidates(
    split: DatasetSplit,
    candidates: dict[str, Pipeline],
) -> tuple[list[dict], dict[str, tuple[np.ndarray, float]]]:
    results = []
    curves: dict[str, tuple[np.ndarray, float]] = {}
    y_test = split.y_test.to_numpy()
    for name, pipeline in candidates.items():
        print(f"Training {name}...")
        pipeline.fit(split.X_train, split.y_train)
        y_prob = pipeline.predict_proba(split.X_test)[:, 1]
        metrics = compute_metrics(y_test, y_prob, threshold=0.5)
        results.append({"model": name, **metrics})
        curves[name] = (y_prob, float(metrics["auprc"]))
    results.sort(key=lambda row: row["auprc"], reverse=True)
    return results, curves


def run_training(config: DomainConfig) -> list[dict]:
    split = load_and_split(config)
    print(
        f"\n=== Training baselines: {config.name} "
        f"(split={split.split_strategy}, train={len(split.y_train)}, test={len(split.y_test)}) ==="
    )
    candidates = build_candidates(split)
    results, curves = evaluate_candidates(split, candidates)
    print_results_table(results, config.name)
    metrics_path = save_results(results, config.name)
    plot_path = save_pr_curves(curves, split.y_test.to_numpy(), config.name)
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved PR curves to {plot_path}")
    return results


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
    run_training(config)


if __name__ == "__main__":
    main()
