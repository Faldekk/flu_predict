"""Przedziały z wcześniejszych błędów OOS dostępnych przed datą prognozy."""
import numpy as np
import pandas as pd


def add_intervals(current: pd.DataFrame, previous: pd.DataFrame, minimum: int = 10) -> pd.DataFrame:
    current = current.copy()
    current["lower90"], current["upper90"], current["calibration_n"] = np.nan, np.nan, 0
    if previous.empty:
        return current
    for (model, disease, horizon, origin), indices in current.groupby(["model", "disease", "horizon", "origin"]).groups.items():
        past = previous[(previous.model == model) & (previous.disease == disease)
                        & (previous.horizon == horizon) & (previous.target_date < origin)]
        past = past[np.isfinite(past.target) & np.isfinite(past.prediction)]
        n = len(past)
        current.loc[indices, "calibration_n"] = n
        if n < minimum:
            continue
        residual = np.abs(np.log1p(past.target) - np.log1p(past.prediction))
        rank = int(np.ceil((n + 1) * 0.9))
        if rank > n:
            continue
        width = np.sort(residual)[rank - 1]
        log = np.log1p(current.loc[indices, "prediction"])
        current.loc[indices, "lower90"] = np.maximum(0, np.expm1(np.maximum(-20, log - width)))
        current.loc[indices, "upper90"] = np.expm1(np.minimum(20, log + width))
    return current
