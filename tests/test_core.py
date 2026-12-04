"""Sprawdzenie chronologii, danych i uruchamiania z innego katalogu."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from epidemiologia.data import atomic_write, ingest, normalize
from epidemiologia.features import build_samples, feature_matrix
from epidemiologia.models import EpidemicModel
from epidemiologia.pipeline import split_before


class EpidemiologyTests(unittest.TestCase):
    def sample_series(self):
        dates = pd.date_range("2024-01-01", periods=120, freq="W-MON")
        return pd.DataFrame(
            {
                "disease": "Grypa",
                "region": "ŁÓDZKIE",
                "date": dates,
                "incidence": np.arange(120, dtype=float),
            }
        )

    def source_frame(self):
        return pd.DataFrame(
            {
                "Choroba": ["Grypa", "COVID-19", "RSV"],
                "Rok": [2024, 2024, 2024],
                "Numer tygodnia": [1, 1, 1],
                "Województwo": ["ŁÓDZKIE", "ŁÓDZKIE", "ŁÓDZKIE"],
                "Liczba przypadków na 100k": [1.0, 2.0, 3.0],
            }
        )

    def test_horizons_follow_calendar_weeks(self):
        samples = build_samples(self.sample_series())
        actual_days = (samples["target_date"] - samples["origin"]).dt.days
        self.assertTrue((actual_days == 7 * samples["horizon"]).all())

    def test_future_values_do_not_change_features(self):
        original = self.sample_series()
        cutoff = original["date"].iloc[60]
        changed = original.copy()
        changed.loc[changed["date"] > cutoff, "incidence"] = 99999

        before = build_samples(original, include_future=True)
        after = build_samples(changed, include_future=True)
        columns = [column for column in before if column != "target"]

        before = before[before["origin"] == cutoff][columns].reset_index(drop=True)
        after = after[after["origin"] == cutoff][columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(before, after)

    def test_missing_target_is_not_filled(self):
        data = self.sample_series().drop(index=59)
        samples = build_samples(data)
        missing_week = pd.Timestamp("2025-02-17")

        self.assertFalse(samples["origin"].eq(missing_week).any())
        self.assertFalse(samples["target_date"].eq(missing_week).any())

        next_week = samples[samples["origin"] == missing_week + pd.Timedelta(weeks=1)]
        self.assertTrue(next_week["missing_lags"].eq(1).all())
        self.assertTrue((next_week["log_lag1"] > 0).all())

    def test_training_labels_precede_validation(self):
        samples = build_samples(self.sample_series())
        training, validation = split_before(samples, pd.Timestamp("2025-01-01"))
        self.assertLess(training["target_date"].max(), validation["origin"].min())

    def test_each_disease_has_its_own_input_indicator(self):
        datasets = []
        for disease in ["Grypa", "COVID-19", "RSV"]:
            observations = self.sample_series()
            observations["disease"] = disease
            datasets.append(observations)

        samples = build_samples(pd.concat(datasets, ignore_index=True))
        features = feature_matrix(samples)
        indicators = [column for column in features if column.startswith("disease_")]

        self.assertEqual(len(indicators), 3)
        self.assertTrue(features[indicators].sum(axis=1).eq(1).all())
        self.assertNotIn("target", features.columns)

    def test_model_is_one_shared_estimator(self):
        samples = build_samples(self.sample_series().iloc[:30])
        model = EpidemicModel().fit(samples)

        self.assertIsInstance(model.estimator, HistGradientBoostingRegressor)
        prediction = model.predict(samples.iloc[:8])
        self.assertEqual(len(prediction), 8)
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue((prediction >= 0).all())

    def test_invalid_iso_week_is_rejected(self):
        frame = self.source_frame()
        frame["Rok"] = 2025
        frame["Numer tygodnia"] = 53

        with self.assertRaises(ValueError):
            normalize(frame)

    def test_duplicate_weeks_are_rejected(self):
        frame = self.source_frame()
        frame = pd.concat([frame, frame.iloc[:1]], ignore_index=True)

        with self.assertRaises(ValueError):
            normalize(frame)

    def test_atomic_write_replaces_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data.txt"
            atomic_write(path, b"before")
            atomic_write(path, b"after")

            self.assertEqual(path.read_bytes(), b"after")
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_metadata_does_not_store_local_user_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            dataset = project / "data"

            with (
                patch("epidemiologia.data.ROOT", project),
                patch("epidemiologia.data.DATA", dataset),
                patch(
                    "epidemiologia.data.PROCESSED_FILE",
                    dataset / "processed/weekly.csv",
                ),
                patch(
                    "epidemiologia.data.pd.read_excel", return_value=self.source_frame()
                ),
            ):
                metadata = ingest(b"sample", source=str(project / "dataset.xlsx"))

            self.assertEqual(metadata["source"], "dataset.xlsx")
            self.assertFalse(Path(metadata["snapshot"]).is_absolute())
            self.assertNotIn(str(project), metadata["snapshot"])

    def test_entrypoints_work_outside_project(self):
        entrypoints = [
            PROJECT_ROOT / "main.py",
            PROJECT_ROOT / "src/epidemiologia/__main__.py",
        ]
        with tempfile.TemporaryDirectory() as directory:
            for entrypoint in entrypoints:
                result = subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", str(entrypoint), "--help"],
                    cwd=directory,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("forecast", result.stdout)


if __name__ == "__main__":
    unittest.main()
