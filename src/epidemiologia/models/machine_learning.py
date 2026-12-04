"""Wspólny model zachorowalności dla chorób, regionów i horyzontów."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..features import feature_matrix
from .base import ForecastModel


MODEL_PARAMETERS = {
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 10,
    "learning_rate": 0.05,
    "early_stopping": False,
    "random_state": 2026,
}


class EpidemicModel(ForecastModel):
    """Uczy względnej zmiany poziomu zachorowań w skali logarytmicznej."""

    def __init__(self, drop_features=None, **parameters):
        self.drop_features = drop_features or []
        self.parameters = {**MODEL_PARAMETERS, **parameters}

    def configuration(self):
        return {
            "model": "hgb",
            "parameters": self.parameters,
            "drop_features": self.drop_features,
        }

    def fit(
        self, samples: pd.DataFrame, history: pd.DataFrame | None = None
    ) -> "EpidemicModel":
        if samples.empty:
            raise ValueError("Brak danych treningowych.")

        features = feature_matrix(samples).drop(
            columns=self.drop_features, errors="ignore"
        )
        self.feature_columns = features.columns
        self.estimator = HistGradientBoostingRegressor(**self.parameters)

        current_level = np.log1p(samples["level"])
        future_level = np.log1p(samples["target"])
        target_change = future_level - current_level

        self.estimator.fit(features, target_change)
        return self

    def predict(self, samples: pd.DataFrame) -> np.ndarray:
        features = feature_matrix(samples)
        features = features.reindex(columns=self.feature_columns, fill_value=0)

        predicted_change = self.estimator.predict(features)
        current_level = np.log1p(samples["level"])
        predicted_level = np.clip(current_level + predicted_change, -20, 15)

        return np.maximum(0, np.expm1(predicted_level))


class LightGBMModel(EpidemicModel):
    """Opcjonalny model; brak biblioteki jest błędem, bez ukrytej zamiany."""

    def fit(self, samples, history=None):
        from lightgbm import LGBMRegressor

        features = feature_matrix(samples)
        self.feature_columns = features.columns
        self.estimator = LGBMRegressor(
            n_estimators=100,
            num_leaves=15,
            min_child_samples=40,
            reg_lambda=10,
            learning_rate=0.05,
            verbosity=-1,
            random_state=2026,
            n_jobs=4,
            deterministic=True,
            force_col_wise=True,
        )
        self.estimator.fit(features, np.log1p(samples.target) - np.log1p(samples.level))
        return self

    def configuration(self):
        return {
            "model": "lightgbm",
            "n_estimators": 100,
            "num_leaves": 15,
            "seed": 2026,
        }


class SeparateDiseaseModel(ForecastModel):
    """Diagnostyczne porównanie wspólnego HGB z oddzielnymi modelami chorób."""

    def fit(self, samples, history=None):
        self.models = {d: EpidemicModel().fit(g) for d, g in samples.groupby("disease")}
        return self

    def predict(self, samples):
        result = np.full(len(samples), np.nan)
        for disease, positions in samples.groupby("disease").indices.items():
            if disease in self.models:
                result[positions] = self.models[disease].predict(
                    samples.iloc[positions]
                )
        return result
