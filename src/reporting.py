from __future__ import annotations

import json
import textwrap
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from src.utils import (
    DATA_DIR,
    FIGURE_DIR,
    OUTPUT_DIR,
    REPORT_DIR,
    ensure_project_directories,
    read_csv,
)


PAGE_COUNT = 13
NAVY = "#17365D"
BLUE = "#2F6B9A"
PALE_BLUE = "#EAF1F7"
INK = "#263445"
MUTED = "#617184"
RULE = "#D6E0E9"


def _new_page(number: int, title: str, section: str) -> plt.Figure:
    figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    figure.text(
        0.08,
        0.972,
        "LOAD RATE PREDICTION  /  TECHNICAL ASSESSMENT",
        fontsize=8,
        color=BLUE,
        fontweight="bold",
        va="top",
    )
    figure.text(
        0.92,
        0.972,
        f"{number:02d} / {PAGE_COUNT:02d}",
        fontsize=8,
        color=MUTED,
        ha="right",
        va="top",
    )
    figure.add_artist(
        Line2D(
            [0.08, 0.92],
            [0.951, 0.951],
            transform=figure.transFigure,
            color=RULE,
            linewidth=0.8,
        )
    )
    figure.text(
        0.08,
        0.925,
        section.upper(),
        fontsize=8,
        color=BLUE,
        fontweight="bold",
        va="top",
    )
    figure.text(
        0.08,
        0.895,
        title,
        fontsize=19,
        color=NAVY,
        fontweight="bold",
        va="top",
    )
    figure.add_artist(
        Line2D(
            [0.08, 0.92],
            [0.075, 0.075],
            transform=figure.transFigure,
            color=RULE,
            linewidth=0.7,
        )
    )
    figure.text(
        0.08,
        0.052,
        "Internal chronological holdout results; final unlabeled performance is not known.",
        fontsize=7.5,
        color=MUTED,
        va="center",
    )
    figure.text(
        0.92,
        0.052,
        f"Page {number}",
        fontsize=7.5,
        color=MUTED,
        ha="right",
        va="center",
    )
    return figure


def _save_page(pdf: PdfPages, figure: plt.Figure) -> None:
    pdf.savefig(figure, facecolor=figure.get_facecolor())
    plt.close(figure)


def _write_paragraphs(
    figure: plt.Figure,
    paragraphs: list[str],
    *,
    x: float = 0.09,
    y: float = 0.85,
    width: int = 102,
    fontsize: float = 9.5,
    line_height: float = 0.019,
) -> float:
    for paragraph in paragraphs:
        lines = textwrap.wrap(paragraph, width=width, break_long_words=False)
        if not lines:
            y -= line_height
            continue
        figure.text(
            x,
            y,
            "\n".join(lines),
            fontsize=fontsize,
            color=INK,
            va="top",
            linespacing=1.3,
        )
        y -= line_height * len(lines) + 0.021
    if y < 0.105:
        raise ValueError(f"Report text exceeded the page's content area (y={y:.3f}).")
    return y


def _add_table(
    figure: plt.Figure,
    *,
    bbox: tuple[float, float, float, float],
    columns: list[str],
    rows: list[list[str]],
    widths: list[float] | None = None,
    fontsize: float = 8.0,
) -> None:
    axis = figure.add_axes(bbox)
    axis.axis("off")
    table = axis.table(
        cellText=rows,
        colLabels=columns,
        colWidths=widths,
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(RULE)
        cell.set_linewidth(0.55)
        cell.get_text().set_color(INK)
        cell.get_text().set_wrap(True)
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif row % 2 == 0:
            cell.set_facecolor(PALE_BLUE)
        else:
            cell.set_facecolor("white")


def _add_image(
    figure: plt.Figure,
    image_path: Path,
    bbox: tuple[float, float, float, float],
    title: str,
) -> None:
    if not image_path.is_file():
        raise FileNotFoundError(f"Required report image is missing: {image_path}")
    axis = figure.add_axes(bbox)
    axis.imshow(plt.imread(image_path))
    axis.set_title(title, fontsize=9, color=NAVY, fontweight="bold", pad=5)
    axis.axis("off")


def _add_workflow_diagram(figure: plt.Figure) -> None:
    axis = figure.add_axes([0.08, 0.12, 0.84, 0.30])
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    rows = [
        [
            "train-test.csv",
            "Inspect + engineer",
            "Train + compare",
            "best_model.pkl",
        ],
        [
            "validation.csv + template",
            "Saved model",
            "Predict + match IDs",
            "validation_predictions.csv",
        ],
        [
            "December inputs",
            "Saved model",
            "december_predictions.csv",
            "score.py chart",
        ],
    ]
    y_values = [0.82, 0.49, 0.16]
    x_values = [0.015, 0.265, 0.515, 0.765]
    box_width = 0.205
    box_height = 0.21
    for row_index, labels in enumerate(rows):
        y = y_values[row_index]
        for index, label in enumerate(labels):
            box = FancyBboxPatch(
                (x_values[index], y),
                box_width,
                box_height,
                boxstyle="round,pad=0.008,rounding_size=0.012",
                linewidth=0.8,
                edgecolor=BLUE,
                facecolor=PALE_BLUE if index in (0, 3) else "white",
            )
            axis.add_patch(box)
            axis.text(
                x_values[index] + box_width / 2,
                y + box_height / 2,
                textwrap.fill(label, width=20),
                ha="center",
                va="center",
                fontsize=7.2,
                color=NAVY,
                fontweight="normal",
            )
            if index < len(labels) - 1:
                axis.annotate(
                    "",
                    xy=(x_values[index + 1] - 0.012, y + box_height / 2),
                    xytext=(x_values[index] + box_width + 0.012, y + box_height / 2),
                    arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.0},
                )


def _cover(pdf: PdfPages, generated_date: str) -> None:
    figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    figure.add_artist(
        Line2D(
            [0.08, 0.08],
            [0.18, 0.86],
            transform=figure.transFigure,
            color=BLUE,
            linewidth=3,
        )
    )
    figure.text(
        0.13,
        0.84,
        "MACHINE LEARNING ENGINEER\nTECHNICAL ASSESSMENT",
        fontsize=9,
        color=BLUE,
        fontweight="bold",
        linespacing=1.5,
        va="top",
    )
    figure.text(
        0.13,
        0.67,
        "Load Rate Prediction\nUsing Machine Learning",
        fontsize=28,
        color=NAVY,
        fontweight="bold",
        linespacing=1.25,
        va="top",
    )
    figure.text(
        0.13,
        0.52,
        "A reproducible regression workflow for freight load-rate estimation.",
        fontsize=12,
        color=INK,
        va="top",
    )
    figure.add_artist(
        Line2D(
            [0.13, 0.87],
            [0.44, 0.44],
            transform=figure.transFigure,
            color=RULE,
            linewidth=1,
        )
    )
    details = [
        ("PROJECT TYPE", "Regression"),
        ("ASSESSMENT", "Machine Learning Engineer Technical Assessment"),
        ("TECHNOLOGY", "Python, Pandas, NumPy, Scikit-learn"),
        ("REPORT DATE", generated_date),
    ]
    y = 0.39
    for label, value in details:
        figure.text(
            0.13,
            y,
            label,
            fontsize=7.5,
            color=BLUE,
            fontweight="bold",
            va="top",
        )
        figure.text(0.39, y, value, fontsize=10, color=INK, va="top")
        y -= 0.065
    figure.text(
        0.13,
        0.09,
        "Prepared from the supplied assessment datasets and scoring script.",
        fontsize=8,
        color=MUTED,
    )
    figure.text(0.87, 0.09, "Page 1 of 13", fontsize=8, color=MUTED, ha="right")
    _save_page(pdf, figure)


def _write_loom_script(
    summary: dict,
    metadata: dict,
    metrics: dict,
    validation_example: pd.DataFrame,
) -> None:
    first = validation_example.iloc[0]
    script = f"""# Loom walkthrough script (about 3 minutes)

**Recording note:** Keep the camera on. Use the timestamps as speaking targets; show the suggested screen content as you talk. Do not present this script as a Loom link.

## 0:00–0:20 | Introduction and objective
**Say:** "Hi, this is my load-rate prediction project for the Machine Learning Engineer assessment. It is a regression task: using the supplied details of each freight load, the model estimates its numerical posted rate. The labeled training target is `posted_rate`."
**Show:** README project overview, then `src/train.py`.

## 0:20–0:45 | Supplied CSV inputs
**Say:** "The company supplied four CSVs. `train-test.csv` has {summary['training_rows']:,} labeled rows; `validation.csv` has {summary['validation_rows']:,} November loads without a rate; the template defines the required ID and prediction columns; and the December inputs describe 31 dates for the chart."
**Show:** `data/` folder and the CSV headers, especially `posted_rate` in the labeled data.

## 0:45–1:15 | Inspection and preprocessing
**Say:** "The training data cover {summary['date_min']} through {summary['date_max']}. There are {summary['duplicate_rows']} duplicate rows and {summary['duplicate_ids']} duplicate IDs. Weight and market index have missing values, and some values fall outside IQR ranges. I investigated these rather than automatically dropping records. Numeric values are imputed and scaled; categories are imputed and one-hot encoded. The sequential `load_id` is excluded as a predictor."
**Show:** `outputs/data_inspection_summary.json` and the EDA figures in `reports/figures/`.

## 1:15–1:45 | Model comparison
**Say:** "I compared a median dummy baseline, Ridge, Extra Trees, and HistGradientBoosting on the same chronological holdout. The holdout begins {metadata['holdout_start_date']}; earlier dates train the models and later dates evaluate them. HistGradientBoosting was selected because it achieved the lowest measured holdout MAE."
**Show:** `outputs/model_comparison.csv` and the model comparison page in the PDF.

## 1:45–2:15 | Internal validation results
**Say:** "On {metrics['rows']:,} held-out rows, the model's MAE was ${metrics['mae']:,.2f}, RMSE was ${metrics['rmse']:,.2f}, and R-squared was {metrics['r2']:.4f}. MAE is the average absolute error in dollars; RMSE penalizes larger errors more; R-squared describes explained variation. These are internal validation results only, not a score for the unlabeled November data."
**Show:** `outputs/evaluation_results.json` and the actual-versus-predicted and residual plots.

## 2:15–2:40 | Final CSV and December chart
**Say:** "The pipeline refits the chosen preprocessing and model on all labeled rows, predicts each validation load, and matches predictions to the template by `load_id`. The output has exactly 12,000 rows and the columns `load_id,predicted_rate`. The supplied scorer also validated 31 December predictions and generated this chart."
**Show:** `outputs/validation_predictions.csv` (including the first row: {first['load_id']}, ${first['predicted_rate']:,.2f}) and `reports/figures/candidate_december.png`.

## 2:40–3:00 | Conclusion
**Say:** "The end-to-end workflow is reproducible with `python run_pipeline.py`. The PDF report and input/output guide explain the process. December inputs omit some training features, and several November locations were not seen during training, so these are limitations to keep in mind. Final validation performance will be determined by the assessment provider. Thank you."
**Show:** `reports/assessment_report.pdf`, then `reports/INPUT_OUTPUT_GUIDE.md`.
"""
    (REPORT_DIR / "loom_script.md").write_text(script, encoding="utf-8")


def generate_report() -> None:
    """Build the assessment report and its synchronized Loom walkthrough script."""
    ensure_project_directories()
    summary = json.loads(
        (OUTPUT_DIR / "data_inspection_summary.json").read_text(encoding="utf-8")
    )
    metrics = json.loads(
        (OUTPUT_DIR / "evaluation_results.json").read_text(encoding="utf-8")
    )
    metadata = json.loads(
        (OUTPUT_DIR / "training_metadata.json").read_text(encoding="utf-8")
    )
    comparison = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
    predictions = read_csv(OUTPUT_DIR / "validation_predictions.csv")
    if len(predictions) != 12_000 or predictions.columns.tolist() != [
        "load_id",
        "predicted_rate",
    ]:
        raise ValueError("Verified validation predictions are required before report generation.")
    if not np.isfinite(predictions["predicted_rate"]).all():
        raise ValueError("Cannot report a prediction sample containing non-finite values.")

    filenames = [
        "train-test.csv",
        "validation.csv",
        "validation-predictions-template.csv",
        "december-chart-inputs.csv",
    ]
    datasets = {name: read_csv(DATA_DIR / name) for name in filenames}
    generated_date = date.today().strftime("%B %d, %Y")

    with PdfPages(REPORT_DIR / "assessment_report.pdf") as pdf:
        pdf.infodict().update(
            {
                "Title": "Load Rate Prediction Using Machine Learning",
                "Subject": "Machine Learning Engineer Technical Assessment",
                "Keywords": "freight, load rate, regression, machine learning",
                "CreationDate": None,
                "ModDate": None,
            }
        )
        _cover(pdf, generated_date)

        figure = _new_page(2, "Executive Summary", "Overview")
        _write_paragraphs(
            figure,
            [
                "This project builds a reproducible regression workflow that estimates freight load rates from the supplied load details. It inspects the labeled data, engineers date and route features, fits preprocessing only on the training partition, compares candidate regressors, and selects a model using a time-ordered holdout.",
                f"The selected model is {metadata['selected_model']}. On an internal chronological holdout of {metrics['rows']:,} rows it achieved MAE ${metrics['mae']:,.2f}, RMSE ${metrics['rmse']:,.2f}, and R-squared {metrics['r2']:.4f}. These scores describe the labeled holdout only; the final November records have no target values and therefore have no measured final score here.",
                "The run generated a saved fitted pipeline, a verified 12,000-row validation submission CSV, 31 December predictions, the chart produced by the company's supplied scorer, diagnostic figures, this PDF report, and a timed Loom walkthrough script.",
                "Problem statement: given a load's origin, destination, coordinates, distance, equipment, weight, date, and available market signals, estimate its numerical rate. The observed target column is `posted_rate`; the final validation input omits that target.",
            ],
            y=0.82,
            width=100,
            fontsize=10,
        )
        _save_page(pdf, figure)

        specs = [
            (
                "train-test.csv",
                "Labeled development and training data",
                f"{len(datasets['train-test.csv']):,} x {datasets['train-test.csv'].shape[1]}",
                "Yes: posted_rate",
                "Load attributes, date, market signals, posted_rate",
            ),
            (
                "validation.csv",
                "Unlabeled November records for final inference",
                f"{len(datasets['validation.csv']):,} x {datasets['validation.csv'].shape[1]}",
                "No",
                "load_id and load attributes; no posted_rate",
            ),
            (
                "validation-predictions-template.csv",
                "Required final submission layout",
                f"{len(datasets['validation-predictions-template.csv']):,} x {datasets['validation-predictions-template.csv'].shape[1]}",
                "No; prediction cells blank",
                "load_id, predicted_rate",
            ),
            (
                "december-chart-inputs.csv",
                "31 fixed daily inputs for scorer chart",
                f"{len(datasets['december-chart-inputs.csv']):,} x {datasets['december-chart-inputs.csv'].shape[1]}",
                "No; prediction cells blank",
                "pickup, delivery, distance, equipment, weight, date, predicted_rate",
            ),
        ]
        figure = _new_page(3, "Dataset Description", "Data")
        _write_paragraphs(
            figure,
            [
                f"The labeled dataset contains {summary['training_rows']:,} rows and {len(summary['training_columns'])} columns. Its dates run from {summary['date_min']} to {summary['date_max']}; the target is `posted_rate`.",
                "Dimensions below are rows x columns. Field names and formats are taken from the supplied CSV headers.",
            ],
            y=0.84,
            width=100,
            fontsize=9.5,
        )
        _add_table(
            figure,
            bbox=(0.075, 0.34, 0.85, 0.37),
            columns=["Filename", "Purpose", "Size", "Target?", "Important fields"],
            rows=[list(row) for row in specs],
            widths=[0.21, 0.22, 0.11, 0.15, 0.31],
            fontsize=7.1,
        )
        _write_paragraphs(
            figure,
            [
                "The training file has 48,000 labeled loads. The validation input has 12,000 November loads and shares the predictor fields, but does not contain the target. The two prediction-input files are separate tasks: one is matched to the November submission template; the other is passed to the supplied December scorer after its prediction column is filled.",
            ],
            y=0.27,
            width=105,
            fontsize=8.5,
            line_height=0.017,
        )
        _save_page(pdf, figure)

        figure = _new_page(4, "Input Data and Execution Workflow", "Workflow")
        input_rows = [
            [
                "train-test.csv",
                "Fit and compare models; the `posted_rate` target is present.",
            ],
            [
                "validation.csv",
                "Predict rates for unlabeled November records.",
            ],
            [
                "validation-predictions-template.csv",
                "Preserve the expected IDs and output columns/order.",
            ],
            [
                "december-chart-inputs.csv",
                "Predict the fixed December daily scenario for the scorer.",
            ],
        ]
        _add_table(
            figure,
            bbox=(0.08, 0.55, 0.84, 0.27),
            columns=["Company-provided input", "Role in this project"],
            rows=input_rows,
            widths=[0.36, 0.64],
            fontsize=8.2,
        )
        figure.text(
            0.08,
            0.49,
            "The workflow below shows how labeled training and the two prediction tasks become deliverables.",
            fontsize=9,
            color=INK,
        )
        _add_workflow_diagram(figure)
        _save_page(pdf, figure)

        figure = _new_page(5, "Exploratory Data Analysis", "Data Quality")
        _write_paragraphs(
            figure,
            [
                f"The development set has {summary['training_rows']:,} rows x {len(summary['training_columns'])} columns. Predictors include 8 numeric fields and 3 categorical fields; `date` is converted to date-derived features. No exact duplicate rows or duplicate `load_id` values were found.",
                f"Missing labeled values: weight {summary['missing_values'].get('weight', 0):,} ({summary['missing_percent'].get('weight', 0):.3f}%) and market_index {summary['missing_values'].get('market_index', 0):,} ({summary['missing_percent'].get('market_index', 0):.3f}%). The target ranges from ${summary['target_summary']['min']:,.2f} to ${summary['target_summary']['max']:,.2f}.",
                f"Outlier investigation used the 1.5 x IQR rule: {summary['outlier_counts_iqr'].get('distance', 0)} distance, {summary['outlier_counts_iqr'].get('weight', 0)} weight, {summary['outlier_counts_iqr'].get('quote_signal', 0)} quote-signal, and {summary['outlier_counts_iqr'].get('posted_rate', 0)} target observations fell beyond their respective fences. These observations were investigated, not automatically removed. {summary['negative_weight_rows']} rows have negative recorded weights and were retained as provided.",
            ],
            y=0.84,
            width=100,
            fontsize=9.1,
            line_height=0.018,
        )
        _add_image(
            figure,
            FIGURE_DIR / "target_distribution.png",
            (0.08, 0.30, 0.84, 0.30),
            "Observed target distribution",
        )
        _add_image(
            figure,
            FIGURE_DIR / "missing_values.png",
            (0.08, 0.12, 0.84, 0.15),
            "Missingness in labeled data",
        )
        _save_page(pdf, figure)

        figure = _new_page(6, "Feature Distributions", "Exploratory Analysis")
        _write_paragraphs(
            figure,
            [
                "These plots show development-set numeric predictor distributions. The source includes continuous route, distance, weight, market-index, and quote-signal fields. Extreme values are visible for review and are not clipped or discarded by this analysis.",
            ],
            y=0.84,
            width=100,
            fontsize=9.4,
        )
        _add_image(
            figure,
            FIGURE_DIR / "numeric_distributions.png",
            (0.075, 0.20, 0.85, 0.54),
            "Numeric predictors in train-test.csv",
        )
        _save_page(pdf, figure)

        figure = _new_page(7, "Relationships and Validation-Set Differences", "Exploratory Analysis")
        _write_paragraphs(
            figure,
            [
                f"Distance has the strongest observed numeric linear correlation with posted_rate (r = {summary['correlation_with_target'].get('distance', float('nan')):.3f}). The validation set has eight pickup/delivery categories not present in the training set: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, and San Diego. OneHotEncoder(handle_unknown='ignore') accepts them without failure, but there is no learned category-specific effect for those locations.",
            ],
            y=0.84,
            width=100,
            fontsize=9,
            line_height=0.018,
        )
        _add_image(
            figure,
            FIGURE_DIR / "correlation_heatmap.png",
            (0.10, 0.48, 0.80, 0.29),
            "Numeric correlation heatmap",
        )
        _add_image(
            figure,
            FIGURE_DIR / "feature_target_relationships.png",
            (0.08, 0.14, 0.84, 0.29),
            "Selected numeric features versus posted_rate",
        )
        _save_page(pdf, figure)

        figure = _new_page(8, "Preprocessing and Feature Engineering", "Method")
        _write_paragraphs(
            figure,
            [
                "Predictor types are determined from the supplied training CSV. The numerical and categorical transformations are bundled with each estimator in a Scikit-learn Pipeline and ColumnTransformer. They are fitted on the training partition during holdout evaluation and refitted on all labeled data for the final model.",
                "Numeric processing: median imputation with missingness indicators, followed by StandardScaler. Categorical processing: most-frequent imputation, then one-hot encoding with unknown categories ignored. The same saved pipeline is reused for every prediction set.",
                "Feature engineering: date becomes month, weekday, and annual sine/cosine terms. When coordinates exist, the model also receives latitude/longitude deltas and a Haversine-style geodesic distance in kilometres. These calculations are derived only from source fields.",
                "The sequential `load_id` is excluded because its ordering is not a stable freight attribute and could leak record order. The target `posted_rate` is never included among predictors. December rows omit coordinates, market_index, and quote_signal; aligned missing inputs are handled by the model's training-fitted imputers.",
            ],
            y=0.84,
            width=102,
            fontsize=9.1,
            line_height=0.018,
        )
        numeric_fields = ", ".join(summary["numeric_features"])
        categorical_fields = ", ".join(summary["categorical_features"])
        _add_table(
            figure,
            bbox=(0.08, 0.28, 0.84, 0.22),
            columns=["Predictor group", "Fields used"],
            rows=[
                ["Numeric", numeric_fields],
                ["Categorical", categorical_fields],
                ["Date-derived", "month, day of week, annual sine/cosine"],
                ["Coordinate-derived", "latitude delta, longitude delta, geodesic km"],
            ],
            widths=[0.23, 0.77],
            fontsize=8.3,
        )
        _save_page(pdf, figure)

        figure = _new_page(9, "Model Development and Comparison", "Validation")
        _write_paragraphs(
            figure,
            [
                f"Dates are ordered: development records cover {summary['date_min']} to {summary['date_max']}, and final validation records are from November. We held out the latest 20% of unique development dates. Training used {metadata['training_rows']:,} records through {metadata['training_end_date']}; the holdout contains {metadata['holdout_rows']:,} records from {metadata['holdout_start_date']} through {metadata['holdout_end_date']}. This chronology tests later records using earlier data, unlike a random split.",
                "Every candidate used the same date cutoff, feature engineering, and train-fitted preprocessing. HistGradientBoosting was selected by the lowest holdout MAE; the selected model was then refitted on all 48,000 labeled rows.",
            ],
            y=0.84,
            width=100,
            fontsize=9.2,
        )
        model_rows = []
        for row in comparison.itertuples(index=False):
            model_rows.append(
                [
                    str(row.model),
                    f"${row.mae:,.3f}",
                    f"${row.rmse:,.3f}",
                    f"{row.r2:.4f}",
                ]
            )
        _add_table(
            figure,
            bbox=(0.10, 0.37, 0.80, 0.30),
            columns=["Model", "MAE ($)", "RMSE ($)", "R-squared"],
            rows=model_rows,
            widths=[0.40, 0.21, 0.21, 0.18],
            fontsize=9,
        )
        _write_paragraphs(
            figure,
            [
                "The median dummy is a baseline without feature learning. Ridge is a regularized linear model; Extra Trees and HistGradientBoosting are tree-based models capable of learning nonlinear feature relationships. The comparison uses the same chronological holdout for a fair assessment.",
            ],
            y=0.29,
            width=100,
            fontsize=8.8,
            line_height=0.017,
        )
        _save_page(pdf, figure)

        figure = _new_page(10, "Internal Holdout Evaluation", "Metrics and Diagnostics")
        _write_paragraphs(
            figure,
            [
                f"Measured on {metrics['rows']:,} held-out labeled rows: MAE ${metrics['mae']:,.3f}; RMSE ${metrics['rmse']:,.3f}; R-squared {metrics['r2']:.4f}. MAE is the average absolute dollar error. RMSE is also in dollars and penalizes large misses more heavily. R-squared compares explained variation with a mean-target baseline; 1 is a perfect fit and values below 0 are worse than that baseline.",
                f"Mean residual (actual minus predicted) is ${metrics['mean_residual_actual_minus_predicted']:,.2f}, indicating some average underprediction on this holdout. The scatter and residual plots help identify deviations and error spread. The results are internal chronological validation only.",
            ],
            y=0.84,
            width=100,
            fontsize=9.1,
        )
        _add_image(
            figure,
            FIGURE_DIR / "actual_vs_predicted.png",
            (0.10, 0.48, 0.80, 0.30),
            "Actual rate versus predicted rate",
        )
        _add_image(
            figure,
            FIGURE_DIR / "residual_analysis.png",
            (0.08, 0.13, 0.84, 0.30),
            "Residuals and residual distribution",
        )
        _save_page(pdf, figure)

        figure = _new_page(11, "Final Prediction Generation", "Submission Output")
        _write_paragraphs(
            figure,
            [
                "The saved best_model.pkl contains the preprocessing and HistGradientBoosting estimator. The prediction script aligns validation fields to the saved feature set, applies the fitted pipeline, and generates a rate for every row. It maps predictions to template rows by `load_id`, preserving the template order rather than relying on row position.",
                "The generated CSV was checked against both source ID sets: exactly 12,000 rows, 12,000 unique and nonmissing IDs, no missing prediction values, finite positive predictions, and exactly two columns in the required order. No index column is written.",
            ],
            y=0.84,
            width=102,
            fontsize=9.4,
        )
        _add_table(
            figure,
            bbox=(0.12, 0.49, 0.76, 0.20),
            columns=["load_id", "predicted_rate"],
            rows=[
                [str(row.load_id), f"{row.predicted_rate:.6f}"]
                for row in predictions.head(3).itertuples(index=False)
            ],
            widths=[0.50, 0.50],
            fontsize=10,
        )
        figure.text(
            0.12,
            0.45,
            "Example rows shown from the generated CSV; rates are illustrative examples, not ground truth.",
            fontsize=8.3,
            color=MUTED,
        )
        _write_paragraphs(
            figure,
            [
                "Primary submission file: `outputs/validation_predictions.csv`",
                "Required header: `load_id,predicted_rate`",
                "The final validation target is unknown. Do not interpret these example predictions as an evaluation score.",
            ],
            y=0.38,
            width=100,
            fontsize=9.2,
            line_height=0.018,
        )
        _save_page(pdf, figure)

        figure = _new_page(12, "December Prediction Chart", "Supplied Scorer")
        _write_paragraphs(
            figure,
            [
                "The chart below is the actual candidate_december.png produced by the supplied, unchanged score.py after it validated the completed December prediction file. It plots predicted rates for December 1–31, 2025.",
                "The company-provided inputs keep pickup Lexington, delivery Fort Wayne, distance 360 miles, equipment Dry Van, and weight 32,000 lb fixed; only date changes. The curve is model output for this scenario, not observed market data or an independently measured December rate.",
            ],
            y=0.84,
            width=102,
            fontsize=9.3,
        )
        _add_image(
            figure,
            FIGURE_DIR / "candidate_december.png",
            (0.08, 0.27, 0.84, 0.40),
            "Candidate chart generated by the supplied score.py",
        )
        _write_paragraphs(
            figure,
            [
                "Scorer result: validated 12,000 final predictions and 31 fixed December predictions; generated `reports/figures/candidate_december.png`.",
            ],
            y=0.21,
            width=105,
            fontsize=8.5,
            line_height=0.017,
        )
        _save_page(pdf, figure)

        figure = _new_page(13, "Deliverables, Limitations and Reproduction", "Conclusion")
        deliverables = [
            ["outputs/validation_predictions.csv", "Primary 12,000-row submission CSV"],
            ["models/best_model.pkl", "Selected preprocessing + fitted model pipeline"],
            ["outputs/model_comparison.csv", "Measured holdout metrics for candidate models"],
            ["outputs/evaluation_results.json", "Internal holdout summary and residual metrics"],
            ["outputs/december_predictions.csv", "Completed copy of December source inputs"],
            ["reports/figures/candidate_december.png", "Chart created by the supplied scorer"],
            ["reports/INPUT_OUTPUT_GUIDE.md", "Beginner guide to supplied inputs and outputs"],
            ["reports/loom_script.md", "Timed script for a 2–3 minute camera-on walkthrough"],
        ]
        _add_table(
            figure,
            bbox=(0.08, 0.45, 0.84, 0.31),
            columns=["Artifact", "Purpose"],
            rows=deliverables,
            widths=[0.52, 0.48],
            fontsize=7.7,
        )
        _write_paragraphs(
            figure,
            [
                f"Conclusion: HistGradientBoosting led on the internal chronological holdout (MAE ${metrics['mae']:,.2f}; RMSE ${metrics['rmse']:,.2f}; R-squared {metrics['r2']:.4f}). Final validation rates are predictions only; actual performance will be determined by the assessment provider.",
                "Limitations: eight November pickup/delivery categories were unseen in training. December inputs omit coordinates and market signals; unknown categories are ignored and missing fields use train-fitted imputations.",
                "From the project root run `python -m pip install -r requirements.txt`, then `python run_pipeline.py`. The runner recreates predictions, metrics, scorer chart, report, and Loom script. See README.md and reports/INPUT_OUTPUT_GUIDE.md.",
            ],
            y=0.40,
            width=112,
            fontsize=8.6,
            line_height=0.016,
        )
        _save_page(pdf, figure)

    _write_loom_script(summary, metadata, metrics, predictions.head(1))
    print(f"Assessment report saved to {REPORT_DIR / 'assessment_report.pdf'}")
    print(f"Loom walkthrough saved to {REPORT_DIR / 'loom_script.md'}")
