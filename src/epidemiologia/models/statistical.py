"""Regresja Ridge i stała, niewybierana na teście specyfikacja SARIMA."""

import warnings
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .machine_learning import EpidemicModel
from .base import ForecastModel


class RidgeModel(EpidemicModel):
    def __init__(self, alpha=100.0):
        self.alpha = alpha

    def fit(self, samples, history=None):
        from ..features import feature_matrix

        x = feature_matrix(samples)
        self.feature_columns = x.columns
        self.estimator = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.estimator.fit(x, np.log1p(samples.target) - np.log1p(samples.level))
        return self

    def configuration(self):
        return {"model": "ridge", "alpha": self.alpha}


class SARIMAModel(ForecastModel):
    def __init__(self, window=156):
        self.window = window

    def fit(self, samples, history=None):
        if history is None:
            raise ValueError("SARIMA wymaga historii.")
        self.history = history.copy()
        self.diagnostics = []
        return self

    def predict(self, samples):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        result = np.full(len(samples), np.nan)
        for (disease, region, origin), positions in samples.groupby(
            ["disease", "region", "origin"]
        ).indices.items():
            observed = self.history[
                (self.history.disease == disease)
                & (self.history.region == region)
                & (self.history.date <= origin)
            ]
            series = (
                observed.set_index("date")
                .incidence.sort_index()
                .asfreq("W-MON")
                .tail(self.window)
            )
            try:
                if series.notna().sum() < 70 or series.index[-1] != origin:
                    raise ValueError(
                        "SARIMA wymaga 70 obserwacji i aktualnego tygodnia."
                    )
                with warnings.catch_warnings(record=True) as caught:
                    fitted = SARIMAX(
                        np.log1p(series.to_numpy(float)),
                        order=(0, 1, 1),
                        seasonal_order=(0, 1, 0, 52),
                    ).fit(disp=False, maxiter=60)
                if not fitted.mle_retvals.get("converged", False):
                    raise ValueError("SARIMA: brak zbieżności optymalizacji.")
                values = np.maximum(0, np.expm1(np.clip(fitted.forecast(8), -20, 15)))
                result[positions] = values[
                    samples.iloc[positions].horizon.to_numpy(int) - 1
                ]
                self.diagnostics.append(
                    {
                        "disease": disease,
                        "region": region,
                        "origin": str(origin),
                        "status": "ok",
                        "warnings": [str(w.message) for w in caught],
                    }
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                self.diagnostics.append(
                    {
                        "disease": disease,
                        "region": region,
                        "origin": str(origin),
                        "status": "failed",
                        "reason": str(error),
                    }
                )
        return result

    def configuration(self):
        return {
            "model": "sarima",
            "order": [0, 1, 1],
            "seasonal_order": [0, 1, 0, 52],
            "window": self.window,
        }
