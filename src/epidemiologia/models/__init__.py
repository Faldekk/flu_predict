"""Rejestr modeli oraz zgodny wstecznie model pierwszej wersji."""

from .base import ForecastModel
from .baseline import BaselineModel
from .machine_learning import EpidemicModel, MODEL_PARAMETERS

MODEL_NAMES = (
    "persistence",
    "seasonal",
    "ridge",
    "sarima",
    "hgb",
    "lightgbm",
    "sir",
    "seir",
    "sirs",
    "seirs",
    "hybrid_ridge",
    "hybrid_hgb",
)


def create_model(name: str, **parameters) -> ForecastModel:
    if name in ("persistence", "seasonal"):
        return BaselineModel(seasonal=name == "seasonal")
    if name == "hgb":
        return EpidemicModel(**parameters)
    if name == "lightgbm":
        from .machine_learning import LightGBMModel

        return LightGBMModel(**parameters)
    if name in ("ridge", "sarima"):
        from .statistical import RidgeModel, SARIMAModel

        return (RidgeModel if name == "ridge" else SARIMAModel)(**parameters)
    if name in ("sir", "seir", "sirs", "seirs"):
        from .compartmental import CompartmentalModel

        return CompartmentalModel(kind=name, **parameters)
    if name.startswith("hybrid_"):
        from .hybrid import HybridModel

        return HybridModel(correction=name.removeprefix("hybrid_"), **parameters)
    raise ValueError(f"Nieznany model: {name}")
