"""Kontrola chronologii selekcji i warunkowej kalibracji."""

import sys
from pathlib import Path
import tempfile
import unittest
import json
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epidemiologia.study import sequential_auto, interval_comparison, freeze
from epidemiologia.validation.calibration import add_intervals
from epidemiologia.dashboard import dashboard
from synthetic import synthetic_panel


def prediction_fixture():
    rows = []
    for fold in range(12):
        origin = pd.Timestamp("2024-01-01") + pd.Timedelta(weeks=fold * 9)
        for model in ("persistence", "ridge"):
            for region in ("ŁÓDZKIE", "POMORSKIE"):
                for horizon in range(1, 9):
                    rows.append(
                        {
                            "fold": fold,
                            "origin": origin,
                            "target_date": origin + pd.Timedelta(weeks=horizon),
                            "disease": "Grypa",
                            "region": region,
                            "horizon": horizon,
                            "model": model,
                            "target": 10.0,
                            "prediction": 12.0 if model == "persistence" else 10.1,
                            "lower90": 0.0,
                            "upper90": 20.0,
                            "season": "2024/2025",
                            "regime": "rising",
                        }
                    )
    return pd.DataFrame(rows)


class StudyTests(unittest.TestCase):
    def test_auto_does_not_use_later_targets(self):
        original = prediction_fixture()
        cutoff = sorted(original.origin.unique())[5]
        changed = original.copy()
        changed.loc[changed.target_date >= cutoff, "target"] = 9999.0
        first, decisions_a = sequential_auto(original)
        second, decisions_b = sequential_auto(changed)
        a = decisions_a[decisions_a.origin <= cutoff].reset_index(drop=True)
        b = decisions_b[decisions_b.origin <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue(
            (
                first.selection_last_target.dropna()
                < first.loc[first.selection_last_target.notna(), "origin"]
            ).all()
        )
        self.assertTrue(
            decisions_a[decisions_a.previous_windows == 0]
            .selected_model.eq("persistence")
            .all()
        )
        self.assertTrue(
            decisions_a[decisions_a.previous_windows >= 3]
            .selected_model.eq("ridge")
            .all()
        )

    def test_regime_calibration_is_region_specific_without_future_data(self):
        past = prediction_fixture()
        past.loc[past.region == "POMORSKIE", "regime"] = "falling"
        past.loc[past.region == "POMORSKIE", "prediction"] = 100.0
        current = (
            past[(past.fold == 11) & (past.model == "ridge") & (past.horizon == 1)]
            .copy()
            .reset_index(drop=True)
        )
        earlier = past[past.fold < 11]
        result = add_intervals(current, earlier, minimum=5, strategy="regime")
        widths = result.upper90 - result.prediction
        self.assertLess(widths.iloc[0], widths.iloc[1])
        self.assertTrue(result.calibration_origins.ge(3).all())

    def test_interval_comparison_uses_identical_targets(self):
        report, predictions = interval_comparison(prediction_fixture())
        self.assertEqual(set(report.interval_strategy), {"pooled", "regime"})
        self.assertEqual(
            report.groupby("interval_strategy").interval_samples.sum().nunique(), 1
        )

    def test_dashboard_offline_and_escaped(self):
        with tempfile.TemporaryDirectory() as directory:
            data = synthetic_panel(10)
            data.loc[0, "region"] = "</script><script>alert(1)</script>"
            path = dashboard(data, directory)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("__EPIDEMIC_DATA__", text)
            self.assertNotIn("</script><script>alert(1)</script>", text)
            self.assertNotIn('src="https://', text)
            self.assertIn("Obserwatorium", text)

    def test_freeze_is_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            data = synthetic_panel(10)
            first = freeze(data, directory)
            before = first.with_suffix(".json").read_bytes()
            second = freeze(data, directory)
            self.assertEqual(first, second)
            self.assertEqual(before, second.with_suffix(".json").read_bytes())


class CurrentVintageCalibrationTests(unittest.TestCase):
    def test_current_bank_is_used_before_old_benchmark(self):
        from epidemiologia.study import calibrate
        from epidemiologia.experiments import forecast_v2

        with tempfile.TemporaryDirectory() as directory:
            data = synthetic_panel(110)
            Path(directory, "model_selection.json").write_text(
                json.dumps({"choices": [{"model": "persistence"}]})
            )
            Path(directory, "benchmark_predictions.csv").write_text(
                "invalid_old_schema\n1\n"
            )
            with patch("builtins.print"):
                bank = calibrate(data, directory)
                result = forecast_v2(data, "persistence", output=directory)
            self.assertEqual(bank.origin.nunique(), 6)
            self.assertEqual(len(result), 384)
            self.assertTrue(result.lower90.notna().all())
            self.assertTrue(
                Path(directory, "current_calibration_metadata.json").exists()
            )
