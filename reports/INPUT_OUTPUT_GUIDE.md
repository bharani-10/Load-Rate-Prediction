# Input and Output Guide

This guide explains which files the assessment provides, how the prediction
pipeline uses them, and which outputs are created. You do not need to type
individual loads, IDs, rates, or other values into the program.

## 1. Files supplied by the company

All source files are in the `data/` folder. Filenames, headers, and formats
below were checked against the actual supplied CSVs.

| Input | Actual size | Purpose |
|---|---:|---|
| `train-test.csv` | 48,000 rows, 14 columns | Labeled data for model development and training. The numerical target is `posted_rate`. |
| `validation.csv` | 12,000 rows, 13 columns | Unlabeled load records requiring predicted rates. Each record has a unique `load_id`; there is no `posted_rate` column. |
| `validation-predictions-template.csv` | 12,000 rows, 2 columns | Provides the required `load_id` and blank `predicted_rate` fields and the expected submission order. |
| `december-chart-inputs.csv` | 31 rows, 7 columns | Fixed December daily scenario inputs. Its blank `predicted_rate` field is filled in a generated copy for the scorer. |

The labeled file contains fields for pickup, delivery, coordinates, distance,
equipment, weight, date, `market_index`, `quote_signal`, and `posted_rate`.
The validation file has the same predictor fields without the target. The
template contains exactly `load_id,predicted_rate`. December inputs contain
pickup, delivery, distance, equipment, weight, date, and `predicted_rate`.
Always rely on the actual CSV headers rather than assuming or inventing
columns.

## 2. Which file trains the model?

`data/train-test.csv` is the only file with the known `posted_rate` target.
The runner uses it to fit and compare regression models. It holds out the
latest dates for internal evaluation before selecting a model. After selection,
the chosen preprocessing and estimator are refitted on all 48,000 labeled
rows and saved as `models/best_model.pkl`.

The `load_id` column identifies records but is sequential, so it is excluded
from the model predictors.

## 3. Which files are used for final prediction?

### November validation predictions

The pipeline loads `data/validation.csv`, applies the saved model, and loads
`data/validation-predictions-template.csv`. It joins predicted rates to the
template by `load_id`, rather than assuming that source files happen to have
the same row order. It checks row counts, uniqueness, complete ID matching,
finite rates, and the required output columns.

The primary submission file is:

```text
outputs/validation_predictions.csv
```

Required structure:

```csv
load_id,predicted_rate
TE-000001,861.0225948852016
```

The example shows the first actual generated prediction row. The completed
file contains exactly 12,000 data rows (excluding the header), has exactly
these two columns, has no missing predictions or duplicate IDs, and preserves
the template's ID ordering.

### December chart predictions

The saved model predicts all 31 rows from
`data/december-chart-inputs.csv`. The completed copy is saved as
`outputs/december_predictions.csv`; the supplied source CSV remains unchanged.
The project then calls the company's original `score.py` with these predictions
to validate them and create:

```text
reports/figures/candidate_december.png
```

December inputs do not include coordinates, `market_index`, or `quote_signal`.
Those missing fields are handled using imputers fitted on the labeled training
data. The chart is a model prediction for the supplied scenario, not observed
market data.

## 4. What the model does

At a high level, the workflow:

1. Inspects the provided data and reports missing values, duplicates,
   distributions, dates, and potential outliers.
2. Derives date and route geometry features when their source columns are
   present.
3. Fits numeric imputation/scaling and categorical imputation/one-hot encoding
   inside a Scikit-learn model pipeline.
4. Compares a median baseline, Ridge, Extra Trees, and HistGradientBoosting on
   the same chronological holdout.
5. Selects HistGradientBoosting by the lowest measured holdout MAE and refits
   the selected pipeline on all labeled training rows.
6. Generates and verifies the November and December prediction files.
7. Runs the supplied scorer and builds the assessment PDF and Loom script.

The internal holdout metrics apply only to labeled held-out training rows.
There is no `posted_rate` target in the final validation input, so final
validation performance cannot be calculated from this project.

## 5. Run from the VS Code terminal

Open the project root in VS Code, then run:

```powershell
python run_pipeline.py
```

If the environment has not been installed yet:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_pipeline.py
```

Successful execution prints the inspection summary, model comparison,
internal holdout metrics, prediction verification, scorer result, and generated
report locations. Errors stop the pipeline instead of being silently ignored.

## 6. Generated output layout

```text
models/
└── best_model.pkl
outputs/
├── data_inspection_summary.json
├── model_comparison.csv
├── evaluation_results.json
├── holdout_predictions.csv
├── validation_predictions.csv       <- primary submission file
└── december_predictions.csv
reports/
├── assessment_report.pdf
├── INPUT_OUTPUT_GUIDE.md
├── loom_script.md
└── figures/
    ├── candidate_december.png       <- scorer-generated chart
    ├── actual_vs_predicted.png
    ├── residual_analysis.png
    └── EDA figures
```

## 7. What to submit

The primary prediction deliverable is `outputs/validation_predictions.csv`.
The assessment also requests the report (which includes the actual
`candidate_december.png`) and a published Loom video URL. Use the script in
`reports/loom_script.md` to record the video, keep the camera on, publish it,
and paste its shareable URL into the company's Loom video field. The script
file is not the video itself.
