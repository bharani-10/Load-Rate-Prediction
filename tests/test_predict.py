import unittest

import numpy as np
import pandas as pd

from src.feature_engineering import engineer_features
from src.predict import match_predictions_to_template


class PredictionMatchingTests(unittest.TestCase):
    def test_predictions_follow_template_id_order(self) -> None:
        ids = [f"TE-{index:06d}" for index in range(1, 12_001)]
        validation = pd.DataFrame({"load_id": ids})
        template = validation.iloc[::-1].reset_index(drop=True)
        result = match_predictions_to_template(template, validation, np.arange(1, 12_001))
        self.assertEqual(result["load_id"].tolist(), template["load_id"].tolist())
        self.assertEqual(result["predicted_rate"].tolist(), list(range(12_000, 0, -1)))
        self.assertEqual(result.columns.tolist(), ["load_id", "predicted_rate"])

    def test_mismatched_ids_are_rejected(self) -> None:
        template = pd.DataFrame({"load_id": [f"TE-{index}" for index in range(12_000)]})
        validation = template.copy()
        validation.loc[0, "load_id"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "IDs do not match"):
            match_predictions_to_template(template, validation, np.ones(12_000))

    def test_december_features_allow_missing_training_columns(self) -> None:
        december = pd.DataFrame(
            {
                "pickup": ["Lexington"],
                "delivery": ["Fort Wayne"],
                "distance": [360.0],
                "weight": [32000.0],
                "equipment": ["Dry Van"],
                "date": ["2025-12-01"],
            }
        )
        engineered = engineer_features(december)
        self.assertEqual(engineered.loc[0, "date_month"], 12.0)
        self.assertNotIn("date", engineered.columns)


if __name__ == "__main__":
    unittest.main()
