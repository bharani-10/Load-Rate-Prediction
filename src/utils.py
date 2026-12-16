from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TARGET_COLUMN = "posted_rate"
ID_COLUMN = "load_id"
EXPECTED_VALIDATION_ROWS = 12_000
RANDOM_STATE = 42


def ensure_project_directories() -> None:
    for path in (OUTPUT_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file does not exist: {path}")
    return pd.read_csv(path)
