from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils import OUTPUT_DIR, FIGURE_DIR, ensure_project_directories


def evaluate_holdout() -> dict:
    ensure_project_directories()
    path = OUTPUT_DIR / "holdout_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Run model training before evaluation; missing {path}")
    results = pd.read_csv(path)
    required = {"actual_rate", "predicted_rate"}
    if not required.issubset(results.columns) or results.empty:
        raise ValueError("Holdout prediction file must contain actual_rate and predicted_rate.")
    actual = pd.to_numeric(results["actual_rate"], errors="raise").to_numpy()
    predicted = pd.to_numeric(results["predicted_rate"], errors="raise").to_numpy()
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Holdout actuals and predictions must be finite.")
    residuals = actual - predicted
    metrics = {
        "evaluation_type": "internal chronological holdout; not final unlabeled validation data",
        "rows": int(len(results)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "mean_residual_actual_minus_predicted": float(np.mean(residuals)),
        "median_absolute_error": float(np.median(np.abs(residuals))),
    }
    (OUTPUT_DIR / "evaluation_results.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    actual_figure, actual_axis = plt.subplots(figsize=(7, 6))
    actual_axis.scatter(actual, predicted, s=9, alpha=0.3, color="#176B73")
    actual_axis.plot([low, high], [low, high], "--", color="#C4553D")
    actual_axis.set(
        title="Chronological holdout: actual vs predicted",
        xlabel="Actual posted rate",
        ylabel="Predicted rate",
    )
    actual_figure.tight_layout()
    actual_figure.savefig(FIGURE_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close(actual_figure)

    residual_figure, residual_axes = plt.subplots(1, 2, figsize=(12, 4.5))
    residual_axes[0].scatter(predicted, residuals, s=9, alpha=0.3, color="#5B8E7D")
    residual_axes[0].axhline(0, linestyle="--", color="#C4553D")
    residual_axes[0].set(
        title="Residuals vs predicted",
        xlabel="Predicted rate",
        ylabel="Actual - predicted",
    )
    residual_axes[1].hist(residuals, bins=45, color="#D99058", edgecolor="white")
    residual_axes[1].axvline(0, linestyle="--", color="#C4553D")
    residual_axes[1].set(title="Residual distribution", xlabel="Actual - predicted", ylabel="Loads")
    residual_figure.tight_layout()
    residual_figure.savefig(FIGURE_DIR / "residual_analysis.png", dpi=160)
    plt.close(residual_figure)

    results = results.assign(residual=residuals, absolute_error=np.abs(residuals))
    if "date" in results:
        monthly = results.assign(month=pd.to_datetime(results["date"]).dt.to_period("M"))
        monthly.groupby("month", observed=True)["residual"].mean().to_csv(
            OUTPUT_DIR / "monthly_mean_residuals.csv", header=["mean_residual"]
        )
    print(
        f"Chronological holdout ({len(results):,} rows): MAE={metrics['mae']:,.3f}, "
        f"RMSE={metrics['rmse']:,.3f}, R2={metrics['r2']:.4f}"
    )
    print(f"Evaluation results saved to {OUTPUT_DIR / 'evaluation_results.json'}")
    return metrics


if __name__ == "__main__":
    evaluate_holdout()
