import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from synthetic import synthetic_panel
from epidemiologia.validation.walk_forward import walk_forward, run_validation
from epidemiologia.validation.calibration import add_intervals
from epidemiologia.validation.metrics import metrics, peak_metrics
from epidemiologia.validation.selection import common_observations, choose_models


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = (
            synthetic_panel(80)
            .query('disease == "Grypa" and region == "ŁÓDZKIE"')
            .copy()
        )

    def test_purge_and_sliding(self):
        for fold in walk_forward(self.data, 3, 4, 24, 40):
            self.assertLess(fold.training.target_date.max(), fold.origin)
            self.assertLessEqual(fold.history.date.max(), fold.origin)
            self.assertEqual(fold.testing.origin.nunique(), 1)
            self.assertGreaterEqual(
                fold.training.origin.min(), fold.origin - pd.Timedelta(weeks=40)
            )

    def test_training_and_prediction_ignore_future_targets(self):
        from epidemiologia.models import create_model

        a = list(walk_forward(self.data, 3, 4, 24))[0]
        changed = self.data.copy()
        changed.loc[changed.date > a.origin, "incidence"] = 99999
        b = list(walk_forward(changed, 3, 4, 24))[0]
        pd.testing.assert_frame_equal(a.training, b.training)
        pa = create_model("ridge").fit(a.training, a.history).predict(a.testing)
        pb = create_model("ridge").fit(b.training, b.history).predict(b.testing)
        np.testing.assert_allclose(pa, pb)

    def test_metrics_and_zero_denominators(self):
        frame = pd.DataFrame(
            {"target": [0.0, 0.0], "prediction": [1.0, 1.0], "mase_scale": [0.0, 0.0]}
        )
        values = metrics(frame)
        self.assertEqual(values["MAE"], 1)
        self.assertEqual(values["bias"], 1)
        self.assertTrue(np.isnan(values["WAPE"]))
        self.assertTrue(np.isnan(values["MASE"]))
        frame = pd.DataFrame(
            {"target": [1.0], "prediction": [1.0], "lower90": [0.0], "upper90": [2.0]}
        )
        values = metrics(frame)
        self.assertEqual(values["coverage90"], 1)
        self.assertAlmostEqual(values["WIS90"], 0.1 / 1.5)

    def test_calibration_excludes_unavailable_targets(self):
        past = pd.DataFrame(
            {
                "model": ["hgb"] * 20,
                "disease": "RSV",
                "horizon": 1,
                "target_date": pd.to_datetime(
                    ["2024-01-01"] * 10 + ["2025-01-01"] * 10
                ),
                "target": [2.0] * 10 + [9999.0] * 10,
                "prediction": 1.0,
            }
        )
        current = pd.DataFrame(
            {
                "model": ["hgb"],
                "disease": ["RSV"],
                "horizon": [1],
                "origin": pd.to_datetime(["2024-06-01"]),
                "prediction": [1.0],
            }
        )
        calibrated = add_intervals(current, past)
        self.assertEqual(calibrated.calibration_n.iloc[0], 10)
        self.assertAlmostEqual(calibrated.upper90.iloc[0], 2)
        self.assertTrue(np.isnan(add_intervals(current, past.iloc[:5]).lower90.iloc[0]))

    def test_common_support_and_model_selection(self):
        predictions, _, _ = run_validation(
            self.data, ["persistence", "seasonal", "ridge"], 3, 4, 24
        )
        # Niedostępny pakiet nie usuwa wyników pozostałych; brak pojedynczej prognozy zmniejsza wspólny zbiór.
        unavailable = predictions[predictions.model == "ridge"].copy()
        unavailable["model"], unavailable["prediction"] = "lightgbm", np.nan
        predictions = pd.concat([predictions, unavailable], ignore_index=True)
        shared, active = common_observations(predictions)
        self.assertNotIn("lightgbm", active)
        self.assertEqual(shared.groupby("model").size().nunique(), 1)
        selection = choose_models(predictions)
        self.assertEqual(len(selection["choices"]), 8)
        self.assertEqual(selection["schema_version"], 2)
        predictions.loc[predictions.model == "ridge", "prediction"] = np.nan
        shared, active = common_observations(predictions)
        self.assertNotIn("ridge", active)

    def test_peak_error_requires_complete_eight_weeks(self):
        frame = pd.DataFrame(
            {
                "model": "persistence",
                "fold": 0,
                "disease": "Grypa",
                "region": "ŁÓDZKIE",
                "origin": pd.Timestamp("2024-01-01"),
                "horizon": range(1, 9),
                "target": [1, 2, 4, 8, 4, 2, 1, 0],
                "prediction": [1, 2, 3, 4, 8, 3, 2, 1],
            }
        )
        result = peak_metrics(frame)
        self.assertEqual(result.peak_timing_error_weeks.iloc[0], 1)
        self.assertEqual(result.peak_magnitude_error.iloc[0], 0)
        self.assertTrue(peak_metrics(frame.iloc[:7]).empty)
