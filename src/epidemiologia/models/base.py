"""Wspólny kontrakt modeli prognozujących zapadalność."""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class ForecastModel(ABC):
    """Historia obejmuje wyłącznie obserwacje dostępne przy treningu."""

    @abstractmethod
    def fit(self, samples: pd.DataFrame, history: pd.DataFrame | None = None):
        """Dopasuj model; etykiety samples muszą być dostępne w dacie treningu."""

    @abstractmethod
    def predict(self, samples: pd.DataFrame) -> np.ndarray:
        """Zwróć nieujemną zapadalność w kolejności wierszy samples."""

    def configuration(self) -> dict:
        return {"model": type(self).__name__}
