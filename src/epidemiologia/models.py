"""Wspólny model zachorowalności dla chorób, regionów i horyzontów."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import feature_matrix


MODEL_PARAMETERS = {
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 10,
    "learning_rate": 0.05,
    "early_stopping": False,
    "random_state": 2026,
}


class EpidemicModel:
    """Uczy względnej zmiany poziomu zachorowań w skali logarytmicznej."""

    def fit(self, samples: pd.DataFrame) -> "EpidemicModel":
        if samples.empty:
            raise ValueError("Brak danych treningowych.")

        features = feature_matrix(samples)
        self.feature_columns = features.columns
        self.estimator = HistGradientBoostingRegressor(**MODEL_PARAMETERS)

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
