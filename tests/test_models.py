import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epidemiologia.models import create_model, ForecastModel
from epidemiologia.data import require_complete_panel
import test_core


class InterfaceTests(unittest.TestCase):
    def test_legacy_and_baseline_interfaces(self):
        from epidemiologia.features import build_samples

        samples = build_samples(test_core.EpidemiologyTests().sample_series().iloc[:40])
        for name in ("hgb", "ridge", "persistence", "seasonal"):
            model = create_model(name).fit(samples)
            self.assertIsInstance(model, ForecastModel)
            self.assertEqual(len(model.predict(samples.iloc[:8])), 8)
            self.assertTrue(np.isfinite(model.predict(samples.iloc[:8])).all())
            self.assertIn("model", model.configuration())

    def test_incomplete_panel_rejected(self):
        with self.assertRaises(ValueError):
            require_complete_panel(
                pd.DataFrame({"disease": ["Grypa"], "region": ["ŁÓDZKIE"]})
            )
