"""SEIRS z korektą uczoną wyłącznie na resztach prognoz historycznych OOS."""

import hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .base import ForecastModel
from .compartmental import CompartmentalModel
from ..features import feature_matrix, build_samples

_OOS_CACHE = {}


class HybridModel(ForecastModel):
    def __init__(self, correction="ridge", inner_folds=3):
        if correction not in ("ridge", "hgb"):
            raise ValueError("Nieznana korekta reszt.")
        self.correction, self.inner_folds = correction, inner_folds

    def configuration(self):
        return {
            "model": f"hybrid_{self.correction}",
            "inner_folds": self.inner_folds,
            "residuals": "purged expanding-window OOS",
            "seed": 2026,
        }

    def fit(self, samples, history=None):
        if history is None:
            raise ValueError("Hybryda wymaga historii.")
        from ..validation.walk_forward import run_validation

        digest = hashlib.sha256(history.to_csv(index=False).encode()).hexdigest()
        key = (digest, self.inner_folds)
        if key not in _OOS_CACHE:
            oos, _, _ = run_validation(
                history, ["seirs"], folds=self.inner_folds, step=8, min_train_weeks=24
            )
            if len(_OOS_CACHE) >= 8:
                _OOS_CACHE.pop(next(iter(_OOS_CACHE)))
            _OOS_CACHE[key] = oos
        oos = _OOS_CACHE[key]
        cutoff = history.date.max()
        oos = oos[
            (oos.target_date < cutoff)
            & np.isfinite(oos.target)
            & np.isfinite(oos.prediction)
        ]
        features = build_samples(history)
        keys = ["disease", "region", "origin", "target_date", "horizon"]
        training = features.merge(
            oos[keys + ["prediction"]], on=keys, validate="one_to_one"
        )
        if len(training) < 64:
            raise ValueError("Za mało poprawnych reszt OOS do korekty hybrydowej.")
        self.residual_training_dates = training[["origin", "target_date"]].copy()
        x = feature_matrix(training)
        self.columns = x.columns
        if self.correction == "ridge":
            self.estimator = make_pipeline(StandardScaler(), Ridge(alpha=100))
        else:
            self.estimator = HistGradientBoostingRegressor(
                max_iter=60,
                max_leaf_nodes=7,
                min_samples_leaf=40,
                l2_regularization=10,
                random_state=2026,
                early_stopping=False,
            )
        self.estimator.fit(x, training.target - training.prediction)
        self.base = CompartmentalModel().fit(samples, history)
        return self

    def predict(self, samples):
        base = self.base.predict(samples)
        x = feature_matrix(samples).reindex(columns=self.columns, fill_value=0)
        result = np.maximum(0, base + self.estimator.predict(x))
        self.diagnostics = self.base.diagnostics
        return result
