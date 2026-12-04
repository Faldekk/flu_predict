import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import importlib.util
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from synthetic import synthetic_panel
from epidemiologia.features import build_samples
from epidemiologia.models import create_model
from epidemiologia.models.machine_learning import SeparateDiseaseModel
from epidemiologia.models.hybrid import HybridModel, _OOS_CACHE


class ExtendedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic_panel(80).query('region == "ŁÓDZKIE"').copy()
        cls.samples = build_samples(cls.data)

    def test_separate_disease_models(self):
        model = SeparateDiseaseModel().fit(self.samples)
        self.assertEqual(len(model.models), 3)
        self.assertTrue(np.isfinite(model.predict(self.samples.iloc[:12])).all())

    @unittest.skipUnless(
        importlib.util.find_spec("lightgbm"), "Optional LightGBM unavailable"
    )
    def test_lightgbm_is_actual_estimator(self):
        from lightgbm import LGBMRegressor

        model = create_model("lightgbm").fit(self.samples)
        self.assertIsInstance(model.estimator, LGBMRegressor)
        self.assertTrue(np.isfinite(model.predict(self.samples.iloc[:8])).all())

    def test_sarima_rejects_insufficient_history(self):
        model = create_model("sarima").fit(self.samples, self.data.iloc[:10])
        self.assertTrue(np.isnan(model.predict(self.samples.iloc[:2])).all())
        self.assertTrue(all(d["status"] == "failed" for d in model.diagnostics))

    def test_hybrid_uses_oos_records_and_excludes_current_target(self):
        _OOS_CACHE.clear()
        keys = ["disease", "region", "origin", "target_date", "horizon", "target"]
        oos = self.samples[keys].copy()
        oos["prediction"] = oos.target * 0.8
        # W teście kontrolujemy kontrakt przekazanych reszt; rzeczywiste pochodzą z run_validation.
        with patch(
            "epidemiologia.validation.walk_forward.run_validation",
            return_value=(oos, pd.DataFrame(), pd.DataFrame()),
        ) as validation:
            for correction in ("ridge", "hgb"):
                model = HybridModel(correction).fit(self.samples, self.data)
                self.assertLess(
                    model.residual_training_dates.target_date.max(),
                    self.data.date.max(),
                )
                future = build_samples(self.data, include_future=True)
                future = future[future.origin == self.data.date.max()].iloc[:8]
                with patch.object(model.base, "predict", return_value=np.full(8, 10.0)):
                    predicted = model.predict(future)
                self.assertTrue(np.isfinite(predicted).all())
                self.assertTrue((predicted >= 0).all())
            self.assertEqual(validation.call_count, 1)
        _OOS_CACHE.clear()

    def test_hybrid_fails_without_oos_history(self):
        _OOS_CACHE.clear()
        empty = self.samples.iloc[:0].assign(prediction=np.nan)
        with patch(
            "epidemiologia.validation.walk_forward.run_validation",
            return_value=(empty, pd.DataFrame(), pd.DataFrame()),
        ):
            with self.assertRaisesRegex(ValueError, "reszt OOS"):
                HybridModel().fit(self.samples, self.data)
        _OOS_CACHE.clear()
