from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.feature_engineering import engineer_features
from src.preprocessing import build_preprocessor
from src.utils import (
    DATA_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    ensure_project_directories,
    read_csv,
)


def _chronological_split(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
    if "date" not in frame.columns:
        raise ValueError("A date column is required for chronological holdout validation.")
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Training data contains missing or invalid dates.")
    unique_dates = np.sort(dates.unique())
    split_index = int(len(unique_dates) * 0.8)
    if split_index <= 0 or split_index >= len(unique_dates):
        raise ValueError("Not enough unique dates to create a chronological holdout.")
    cutoff = pd.Timestamp(unique_dates[split_index])
    train_indices = np.flatnonzero((dates < cutoff).to_numpy())
    holdout_indices = np.flatnonzero((dates >= cutoff).to_numpy())
    if not len(train_indices) or not len(holdout_indices):
        raise ValueError("Chronological split produced an empty partition.")
    return train_indices, holdout_indices, cutoff.strftime("%Y-%m-%d")


def _model_candidates() -> dict[str, object]:
    return {
        "DummyRegressor_median": DummyRegressor(strategy="median"),
        "Ridge": Ridge(alpha=10.0),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=160,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=160,
            max_leaf_nodes=31,
            learning_rate=0.08,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
    }


def train_model() -> dict:
    ensure_project_directories()
    data = read_csv(DATA_DIR / "train-test.csv")
    if TARGET_COLUMN not in data:
        raise ValueError(f"Required target column {TARGET_COLUMN!r} is missing.")
    y = pd.to_numeric(data[TARGET_COLUMN], errors="raise")
    source_features = data.drop(columns=[TARGET_COLUMN, "load_id"], errors="ignore")
    engineered = engineer_features(source_features)
    if engineered.empty or engineered.columns.empty:
        raise ValueError("No usable predictor features were found.")

    categorical_features = [
        column
        for column in ("pickup", "delivery", "equipment")
        if column in engineered.columns
    ]
    numeric_features = [column for column in engineered.columns if column not in categorical_features]
    train_indices, holdout_indices, cutoff = _chronological_split(data)
    x_train = engineered.iloc[train_indices]
    x_holdout = engineered.iloc[holdout_indices]
    y_train = y.iloc[train_indices]
    y_holdout = y.iloc[holdout_indices]

    comparison: list[dict] = []
    fitted_candidates: dict[str, Pipeline] = {}
    for name, estimator in _model_candidates().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = np.asarray(pipeline.predict(x_holdout), dtype=float)
        if not np.isfinite(predictions).all():
            raise ValueError(f"{name} produced non-finite holdout predictions.")
        metrics = {
            "model": name,
            "mae": float(mean_absolute_error(y_holdout, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_holdout, predictions))),
            "r2": float(r2_score(y_holdout, predictions)),
        }
        comparison.append(metrics)
        fitted_candidates[name] = pipeline
        print(
            f"{name}: MAE={metrics['mae']:,.3f}, "
            f"RMSE={metrics['rmse']:,.3f}, R2={metrics['r2']:.4f}"
        )

    comparison_frame = pd.DataFrame(comparison).sort_values("mae", ascending=True)
    comparison_path = OUTPUT_DIR / "model_comparison.csv"
    comparison_frame.to_csv(comparison_path, index=False)
    best_name = str(comparison_frame.iloc[0]["model"])
    best_pipeline = _model_candidates()[best_name]
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("model", best_pipeline),
        ]
    )
    final_pipeline.fit(engineered, y)

    holdout_predictions = fitted_candidates[best_name].predict(x_holdout)
    holdout_result = pd.DataFrame(
        {
            "load_id": data.iloc[holdout_indices]["load_id"].to_numpy()
            if "load_id" in data.columns
            else holdout_indices,
            "date": data.iloc[holdout_indices]["date"].to_numpy(),
            "actual_rate": y_holdout.to_numpy(),
            "predicted_rate": holdout_predictions,
        }
    )
    holdout_result.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)

    bundle = {
        "model": final_pipeline,
        "source_features": source_features.columns.tolist(),
        "engineered_features": engineered.columns.tolist(),
        "selected_model": best_name,
        "target": TARGET_COLUMN,
        "validation_strategy": "chronological 80/20 split by unique date",
        "holdout_start_date": cutoff,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    model_path = MODEL_DIR / "best_model.pkl"
    joblib.dump(bundle, model_path)
    metadata = {
        "selected_model": best_name,
        "selection_metric": "mae",
        "validation_strategy": bundle["validation_strategy"],
        "holdout_start_date": cutoff,
        "training_rows": int(len(train_indices)),
        "holdout_rows": int(len(holdout_indices)),
        "training_start_date": str(data.iloc[train_indices]["date"].min()),
        "training_end_date": str(data.iloc[train_indices]["date"].max()),
        "holdout_end_date": str(data.iloc[holdout_indices]["date"].max()),
        "metrics": comparison_frame.iloc[0].to_dict(),
    }
    (OUTPUT_DIR / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=float), encoding="utf-8"
    )
    print(f"Selected model by chronological holdout MAE: {best_name}")
    print(f"Final pipeline (refit on all labeled rows) saved to {model_path}")
    print(f"Model comparison saved to {comparison_path}")
    return metadata


if __name__ == "__main__":
    train_model()
