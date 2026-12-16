from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import engineer_features
from src.utils import (
    DATA_DIR,
    EXPECTED_VALIDATION_ROWS,
    MODEL_DIR,
    OUTPUT_DIR,
    ensure_project_directories,
    read_csv,
)


def match_predictions_to_template(
    template: pd.DataFrame,
    validation: pd.DataFrame,
    values: np.ndarray,
) -> pd.DataFrame:
    """Attach predictions by load_id while preserving template ordering."""
    for label, frame in (("template", template), ("validation", validation)):
        if "load_id" not in frame.columns:
            raise ValueError(f"{label} is missing the required load_id column.")
        if frame["load_id"].isna().any() or frame["load_id"].duplicated().any():
            raise ValueError(f"{label} contains missing or duplicate load_id values.")
    if len(template) != EXPECTED_VALIDATION_ROWS or len(validation) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(
            f"Expected exactly {EXPECTED_VALIDATION_ROWS:,} rows in both validation inputs."
        )
    if set(template["load_id"]) != set(validation["load_id"]):
        missing = set(template["load_id"]) - set(validation["load_id"])
        extra = set(validation["load_id"]) - set(template["load_id"])
        raise ValueError(
            f"Template and validation IDs do not match (missing={len(missing)}, extra={len(extra)})."
        )
    values = np.asarray(values, dtype=float)
    if len(values) != len(validation) or not np.isfinite(values).all():
        raise ValueError("Predictions must be finite and have one value for every validation row.")
    if (values <= 0).any():
        raise ValueError("Predictions must be strictly positive for the supplied scorer.")

    prediction_by_id = pd.Series(values, index=validation["load_id"].to_numpy())
    result = template[["load_id"]].copy()
    result["predicted_rate"] = result["load_id"].map(prediction_by_id)
    if result["predicted_rate"].isna().any():
        raise ValueError("At least one template ID could not be matched to a prediction.")
    return result


def _predict(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    source_features = list(bundle["source_features"])
    aligned = frame.reindex(columns=source_features)
    engineered = engineer_features(aligned)
    engineered = engineered.reindex(columns=bundle["engineered_features"])
    predictions = np.asarray(bundle["model"].predict(engineered), dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("The saved model produced non-finite predictions.")
    # The provided scorer rejects non-positive rates; predictions are bounded to its valid domain.
    return np.maximum(predictions, 0.01)


def generate_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_project_directories()
    model_path = MODEL_DIR / "best_model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(f"Train the model before prediction; missing {model_path}")
    bundle = joblib.load(model_path)
    validation = read_csv(DATA_DIR / "validation.csv")
    template = read_csv(DATA_DIR / "validation-predictions-template.csv")
    validation_predictions = _predict(bundle, validation)
    output = match_predictions_to_template(template, validation, validation_predictions)
    if list(output.columns) != ["load_id", "predicted_rate"]:
        raise AssertionError("Final prediction output does not have the required two-column schema.")
    output.to_csv(OUTPUT_DIR / "validation_predictions.csv", index=False)

    december = read_csv(DATA_DIR / "december-chart-inputs.csv")
    december_predictions = _predict(bundle, december)
    december_output = december.copy()
    december_output["predicted_rate"] = december_predictions
    december_output.to_csv(OUTPUT_DIR / "december_predictions.csv", index=False)

    print(
        f"Verified {len(output):,} template IDs and wrote "
        f"{OUTPUT_DIR / 'validation_predictions.csv'}"
    )
    print(
        f"Wrote {len(december_output)} December rates to "
        f"{OUTPUT_DIR / 'december_predictions.csv'}"
    )
    return output, december_output


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final validation and December predictions.")
    parser.parse_args()
    generate_predictions()


if __name__ == "__main__":
    main()
