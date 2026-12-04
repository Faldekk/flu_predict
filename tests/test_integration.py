import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from synthetic import synthetic_panel
from epidemiologia.experiments import forecast_v2, benchmark, experiment_metadata


class IntegrationTests(unittest.TestCase):
    def test_full_offline_forecast_384_and_missing_week(self):
        data = synthetic_panel(80)
        data = data.drop(data.index[20])
        with tempfile.TemporaryDirectory() as directory:
            with patch("builtins.print"):
                result = forecast_v2(data, "hgb", output=directory)
            self.assertEqual(len(result), 384)
            self.assertEqual(result.groupby(["disease", "region"]).size().min(), 8)
            self.assertTrue(np.isfinite(result.prediction).all())
            self.assertTrue((result.prediction >= 0).all())
            self.assertTrue(Path(directory, "forecast.csv").exists())
            self.assertEqual(len(list(Path(directory, "prospective").glob("*.csv"))), 1)

    def test_auto_rejects_future_selection(self):
        import json

        data = synthetic_panel(80)
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "model_selection.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "last_target_date": "2030-01-01",
                        "choices": [
                            {"disease": "Grypa", "horizon": 1, "model": "persistence"}
                        ],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "późniejszych"):
                forecast_v2(data, "auto", output=directory)

    def test_offline_benchmark_reports_and_auto(self):
        data = synthetic_panel(80)
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch("builtins.print"),
                patch("epidemiologia.experiments.plot_benchmark"),
            ):
                summary, predictions = benchmark(
                    data,
                    ["persistence", "ridge"],
                    folds=3,
                    step=4,
                    output=directory,
                    min_train_weeks=24,
                )
                forecast = forecast_v2(data, "auto", output=directory)
            self.assertEqual(len(forecast), 384)
            self.assertEqual(len(summary), 6)
            self.assertEqual(set(predictions.fold), {0, 1, 2})
            self.assertTrue(Path(directory, "experiment_metadata.json").exists())
            present = forecast.lower90.notna()
            self.assertTrue(
                (
                    forecast.loc[present, "lower90"]
                    <= forecast.loc[present, "prediction"]
                ).all()
            )
            self.assertTrue(
                (
                    forecast.loc[present, "prediction"]
                    <= forecast.loc[present, "upper90"]
                ).all()
            )

    def test_hash_depends_on_actual_subset_and_not_row_order(self):
        data = synthetic_panel(16)
        a = experiment_metadata(data, {})
        b = experiment_metadata(data.sample(frac=1, random_state=1), {})
        c = experiment_metadata(data.iloc[:-1], {})
        self.assertEqual(a["data_sha256"], b["data_sha256"])
        self.assertNotEqual(a["data_sha256"], c["data_sha256"])


class RevisionCalibrationTests(unittest.TestCase):
    def test_revision_removes_only_changed_targets(self):
        from epidemiologia.features import build_samples

        data = synthetic_panel(80)
        samples = build_samples(data)
        origin = sorted(samples.origin.unique())[40]
        bank = samples[samples.origin == origin][
            [
                "disease",
                "region",
                "origin",
                "target_date",
                "horizon",
                "target",
                "persistence",
            ]
        ].copy()
        bank["model"] = "persistence"
        bank["prediction"] = bank.persistence
        bank.loc[bank.index[0], "target"] = 99999.0
        with tempfile.TemporaryDirectory() as directory:
            bank.to_csv(Path(directory, "benchmark_predictions.csv"), index=False)
            with patch("builtins.print"):
                result = forecast_v2(data, "persistence", output=directory)
            self.assertTrue(result.lower90.notna().all())
            self.assertEqual(result.calibration_n.min(), 15)
            self.assertEqual(result.calibration_n.max(), 16)
