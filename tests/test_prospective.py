import sys
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epidemiologia.experiments import evaluate_prospective


class ProspectiveTests(unittest.TestCase):
    def make_snapshot(self, directory):
        snapshot = Path(directory, "prospective", "test.csv")
        snapshot.parent.mkdir()
        frame = pd.DataFrame(
            {
                "model": "persistence",
                "disease": "RSV",
                "region": "ŁÓDZKIE",
                "origin": "2025-01-06",
                "target_date": ["2025-01-13", "2025-01-20"],
                "horizon": [1, 2],
                "prediction": [1.0, 2.0],
                "lower90": [0.0, 0.0],
                "upper90": [4.0, 4.0],
            }
        )
        content = frame.to_csv(index=False).encode()
        snapshot.write_bytes(content)
        snapshot.with_suffix(".json").write_text(
            json.dumps(
                {
                    "created_utc": "2025-01-15T12:00:00+00:00",
                    "configuration": {
                        "forecast_sha256": hashlib.sha256(content).hexdigest()
                    },
                }
            )
        )
        actual = pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-01-13", "2025-01-20"]),
                "disease": "RSV",
                "region": "ŁÓDZKIE",
                "incidence": [999.0, 2.0],
            }
        )
        return snapshot, actual

    def test_only_not_yet_started_weeks_at_issue_time(self):
        with tempfile.TemporaryDirectory() as directory:
            _, data = self.make_snapshot(directory)
            result = evaluate_prospective(data, directory)
            self.assertEqual(result.samples.sum(), 1)
            self.assertEqual(result.MAE.iloc[0], 0)

    def test_altered_snapshot_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data = self.make_snapshot(directory)
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "integralność"):
                evaluate_prospective(data, directory)
