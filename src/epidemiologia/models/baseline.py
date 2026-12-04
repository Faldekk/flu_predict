"""Jawne modele odniesienia bez dopasowania parametrów."""

import numpy as np
from .base import ForecastModel


class BaselineModel(ForecastModel):
    def __init__(self, seasonal: bool = False):
        self.seasonal = seasonal

    def fit(self, samples, history=None):
        return self

    def predict(self, samples):
        return samples["seasonal" if self.seasonal else "persistence"].to_numpy(float)

    def configuration(self):
        return {"model": "seasonal" if self.seasonal else "persistence"}
