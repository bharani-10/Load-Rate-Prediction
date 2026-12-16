from __future__ import annotations

import subprocess
import sys

from src.data_inspection import inspect_data
from src.evaluation import evaluate_holdout
from src.predict import generate_predictions
from src.reporting import generate_report
from src.train import train_model
from src.utils import ROOT_DIR


def main() -> None:
    print("Stage 1/6: inspect supplied data")
    inspect_data()
    print("Stage 2/6: train, compare, and refit the selected model")
    train_model()
    print("Stage 3/6: evaluate the internal chronological holdout")
    evaluate_holdout()
    print("Stage 4/6: generate and verify final predictions")
    generate_predictions()
    print("Stage 5/6: run the supplied December scorer")
    subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "score.py"),
            "--predictions",
            "outputs/validation_predictions.csv",
            "--december-predictions",
            "outputs/december_predictions.csv",
            "--output-dir",
            "reports/figures",
        ],
        cwd=ROOT_DIR,
        check=True,
    )
    print("Stage 6/6: generate the assessment report and Loom script")
    generate_report()
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
