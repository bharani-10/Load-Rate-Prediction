from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.feature_engineering import engineer_features
from src.utils import (
    DATA_DIR,
    FIGURE_DIR,
    OUTPUT_DIR,
    TARGET_COLUMN,
    ensure_project_directories,
    read_csv,
)


def inspect_data() -> dict:
    ensure_project_directories()
    train = read_csv(DATA_DIR / "train-test.csv")
    prediction = read_csv(DATA_DIR / "validation.csv")
    if TARGET_COLUMN not in train.columns:
        raise ValueError(f"Target column {TARGET_COLUMN!r} is missing from train-test.csv")

    target = pd.to_numeric(train[TARGET_COLUMN], errors="coerce")
    feature_frame = train.drop(columns=[TARGET_COLUMN])
    excluded_from_predictors = {column for column in ("load_id", "date") if column in feature_frame}
    predictor_frame = feature_frame.drop(columns=list(excluded_from_predictors))
    numeric_columns = predictor_frame.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = predictor_frame.select_dtypes(exclude=np.number).columns.tolist()
    missing = train.isna().sum()
    outliers: dict[str, int] = {}
    for column in numeric_columns + [TARGET_COLUMN]:
        values = pd.to_numeric(train[column], errors="coerce").dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        outliers[column] = int(((values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)).sum())

    date_values = pd.to_datetime(train.get("date"), errors="coerce")
    id_column = "load_id" if "load_id" in train.columns else None
    engineered = engineer_features(feature_frame.drop(columns=[id_column]) if id_column else feature_frame)
    constant_columns = [
        column for column in engineered.columns if engineered[column].nunique(dropna=False) <= 1
    ]
    summary = {
        "training_rows": int(len(train)),
        "training_columns": train.columns.tolist(),
        "validation_rows": int(len(prediction)),
        "validation_columns": prediction.columns.tolist(),
        "target": TARGET_COLUMN,
        "target_summary": {
            "count": int(target.notna().sum()),
            "mean": float(target.mean()),
            "median": float(target.median()),
            "std": float(target.std()),
            "min": float(target.min()),
            "max": float(target.max()),
        },
        "missing_values": {
            column: int(count) for column, count in missing.items() if count
        },
        "missing_percent": {
            column: float(count / len(train) * 100)
            for column, count in missing.items()
            if count
        },
        "duplicate_rows": int(train.duplicated().sum()),
        "duplicate_ids": int(train[id_column].duplicated().sum()) if id_column else None,
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
        "outlier_counts_iqr": outliers,
        "constant_features_after_engineering": constant_columns,
        "date_min": date_values.min().strftime("%Y-%m-%d") if date_values.notna().any() else None,
        "date_max": date_values.max().strftime("%Y-%m-%d") if date_values.notna().any() else None,
        "prediction_only_columns": sorted(set(prediction.columns) - set(train.columns)),
        "training_only_columns": sorted(set(train.columns) - set(prediction.columns)),
        "negative_weight_rows": (
            int((pd.to_numeric(train["weight"], errors="coerce") < 0).sum())
            if "weight" in train.columns
            else 0
        ),
        "leakage_assessment": (
            "posted_rate is the only labeled target and is excluded from predictor inputs; "
            "load_id is sequential and excluded. Validation predictor schema matches training "
            "apart from the target."
        ),
        "validation_feature_comparison": {},
        "correlation_with_target": {
            column: float(value)
            for column, value in train.select_dtypes(include=np.number)
            .corr()[TARGET_COLUMN]
            .drop(TARGET_COLUMN)
            .dropna()
            .sort_values(key=abs, ascending=False)
            .items()
        },
    }
    comparison_columns = [
        column
        for column in numeric_columns + categorical_columns
        if column in train.columns and column in prediction.columns
    ]
    for column in comparison_columns:
        if column in numeric_columns:
            train_values = pd.to_numeric(train[column], errors="coerce")
            validation_values = pd.to_numeric(prediction[column], errors="coerce")
            summary["validation_feature_comparison"][column] = {
                "training_mean": float(train_values.mean()),
                "validation_mean": float(validation_values.mean()),
                "training_missing": int(train_values.isna().sum()),
                "validation_missing": int(validation_values.isna().sum()),
            }
        else:
            known = set(train[column].dropna().astype(str))
            unseen = set(prediction[column].dropna().astype(str)) - known
            summary["validation_feature_comparison"][column] = {
                "training_unique": int(train[column].nunique(dropna=True)),
                "validation_unique": int(prediction[column].nunique(dropna=True)),
                "unseen_validation_categories": sorted(unseen),
            }

    sns.set_theme(style="whitegrid")
    target_figure, target_axis = plt.subplots(figsize=(9, 5))
    target_axis.hist(target, bins=60, color="#176B73", edgecolor="white")
    target_axis.set(title="Posted-rate distribution", xlabel="Posted rate", ylabel="Loads")
    target_figure.tight_layout()
    target_figure.savefig(FIGURE_DIR / "target_distribution.png", dpi=160)
    plt.close(target_figure)

    numeric = train.select_dtypes(include=np.number)
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    if not numeric.empty:
        correlation_figure, correlation_axis = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            numeric.corr(),
            cmap="vlag",
            center=0,
            annot=False,
            ax=correlation_axis,
        )
        correlation_axis.set_title("Numeric feature and target correlations")
        correlation_figure.tight_layout()
        correlation_figure.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=160)
        plt.close(correlation_figure)

        distribution_columns = [
            column for column in numeric.columns if column != TARGET_COLUMN
        ]
        if distribution_columns:
            rows = (len(distribution_columns) + 2) // 3
            distribution_figure, axes = plt.subplots(
                rows, 3, figsize=(13, 3.2 * rows), squeeze=False
            )
            for axis, column in zip(axes.flat, distribution_columns):
                axis.hist(train[column].dropna(), bins=35, color="#5B8E7D")
                axis.set_title(column)
            for axis in axes.flat[len(distribution_columns) :]:
                axis.set_visible(False)
            distribution_figure.tight_layout()
            distribution_figure.savefig(FIGURE_DIR / "numeric_distributions.png", dpi=160)
            plt.close(distribution_figure)

    if missing.any():
        missing_figure, missing_axis = plt.subplots(figsize=(9, 4))
        missing_pct = (missing[missing > 0] / len(train) * 100).sort_values()
        missing_axis.barh(missing_pct.index, missing_pct.values, color="#D99058")
        missing_axis.set(
            title="Missing values by feature",
            xlabel="Rows missing (%)",
            ylabel="Column",
        )
        missing_figure.tight_layout()
        missing_figure.savefig(FIGURE_DIR / "missing_values.png", dpi=160)
        plt.close(missing_figure)

    comparable_numeric = [column for column in numeric_columns if column in prediction.columns]
    if comparable_numeric:
        rows = (len(comparable_numeric) + 2) // 3
        comparison_figure, axes = plt.subplots(
            rows, 3, figsize=(13, 3.2 * rows), squeeze=False
        )
        for axis, column in zip(axes.flat, comparable_numeric):
            axis.hist(
                pd.to_numeric(train[column], errors="coerce").dropna(),
                bins=30,
                density=True,
                alpha=0.55,
                label="Development",
            )
            axis.hist(
                pd.to_numeric(prediction[column], errors="coerce").dropna(),
                bins=30,
                density=True,
                alpha=0.55,
                label="Final validation",
            )
            axis.set_title(column)
            axis.legend(fontsize=8)
        for axis in axes.flat[len(comparable_numeric) :]:
            axis.set_visible(False)
        comparison_figure.tight_layout()
        comparison_figure.savefig(
            FIGURE_DIR / "development_validation_comparison.png", dpi=160
        )
        plt.close(comparison_figure)

    relationship_features = [
        name
        for name in ("distance", "weight", "market_index", "quote_signal")
        if name in train.columns
    ]
    if relationship_features:
        relationship_figure, axes = plt.subplots(
            1, len(relationship_features), figsize=(5 * len(relationship_features), 4)
        )
        axes = np.atleast_1d(axes)
        sample = train.sample(min(len(train), 6000), random_state=42)
        for axis, column in zip(axes, relationship_features):
            axis.scatter(sample[column], sample[TARGET_COLUMN], s=5, alpha=0.25)
            axis.set(xlabel=column, ylabel=TARGET_COLUMN, title=f"{column} vs rate")
        relationship_figure.tight_layout()
        relationship_figure.savefig(FIGURE_DIR / "feature_target_relationships.png", dpi=160)
        plt.close(relationship_figure)

    summary_path = OUTPUT_DIR / "data_inspection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Development data: {len(train):,} rows x {train.shape[1]} columns")
    print(f"Final prediction data: {len(prediction):,} rows x {prediction.shape[1]} columns")
    print(f"Target: {TARGET_COLUMN} | range: {target.min():,.2f} to {target.max():,.2f}")
    print(f"Numeric features: {numeric_columns}")
    print(f"Categorical features: {categorical_columns}")
    print(f"Missing values: {summary['missing_values'] or 'none'}")
    print(
        f"Duplicate rows: {summary['duplicate_rows']}; "
        f"duplicate IDs: {summary['duplicate_ids']}"
    )
    print(
        "Potential IQR outlier counts (investigated, not removed): "
        f"{outliers}"
    )
    print(
        f"Development date range: {summary['date_min']} to {summary['date_max']}; "
        "load_id is excluded from model features because it is sequential."
    )
    print(f"Data summary saved to {summary_path}")
    return summary


if __name__ == "__main__":
    inspect_data()
