# Loom walkthrough script (about 3 minutes)

**Recording note:** Keep the camera on. Use the timestamps as speaking targets; show the suggested screen content as you talk. Do not present this script as a Loom link.

## 0:00–0:20 | Introduction and objective
**Say:** "Hi, this is my load-rate prediction project for the Machine Learning Engineer assessment. It is a regression task: using the supplied details of each freight load, the model estimates its numerical posted rate. The labeled training target is `posted_rate`."
**Show:** README project overview, then `src/train.py`.

## 0:20–0:45 | Supplied CSV inputs
**Say:** "The company supplied four CSVs. `train-test.csv` has 48,000 labeled rows; `validation.csv` has 12,000 November loads without a rate; the template defines the required ID and prediction columns; and the December inputs describe 31 dates for the chart."
**Show:** `data/` folder and the CSV headers, especially `posted_rate` in the labeled data.

## 0:45–1:15 | Inspection and preprocessing
**Say:** "The training data cover 2025-01-01 through 2025-10-31. There are 0 duplicate rows and 0 duplicate IDs. Weight and market index have missing values, and some values fall outside IQR ranges. I investigated these rather than automatically dropping records. Numeric values are imputed and scaled; categories are imputed and one-hot encoded. The sequential `load_id` is excluded as a predictor."
**Show:** `outputs/data_inspection_summary.json` and the EDA figures in `reports/figures/`.

## 1:15–1:45 | Model comparison
**Say:** "I compared a median dummy baseline, Ridge, Extra Trees, and HistGradientBoosting on the same chronological holdout. The holdout begins 2025-09-01; earlier dates train the models and later dates evaluate them. HistGradientBoosting was selected because it achieved the lowest measured holdout MAE."
**Show:** `outputs/model_comparison.csv` and the model comparison page in the PDF.

## 1:45–2:15 | Internal validation results
**Say:** "On 9,523 held-out rows, the model's MAE was $146.16, RMSE was $643.45, and R-squared was 0.8222. MAE is the average absolute error in dollars; RMSE penalizes larger errors more; R-squared describes explained variation. These are internal validation results only, not a score for the unlabeled November data."
**Show:** `outputs/evaluation_results.json` and the actual-versus-predicted and residual plots.

## 2:15–2:40 | Final CSV and December chart
**Say:** "The pipeline refits the chosen preprocessing and model on all labeled rows, predicts each validation load, and matches predictions to the template by `load_id`. The output has exactly 12,000 rows and the columns `load_id,predicted_rate`. The supplied scorer also validated 31 December predictions and generated this chart."
**Show:** `outputs/validation_predictions.csv` (including the first row: TE-000001, $861.02) and `reports/figures/candidate_december.png`.

## 2:40–3:00 | Conclusion
**Say:** "The end-to-end workflow is reproducible with `python run_pipeline.py`. The PDF report and input/output guide explain the process. December inputs omit some training features, and several November locations were not seen during training, so these are limitations to keep in mind. Final validation performance will be determined by the assessment provider. Thank you."
**Show:** `reports/assessment_report.pdf`, then `reports/INPUT_OUTPUT_GUIDE.md`.
