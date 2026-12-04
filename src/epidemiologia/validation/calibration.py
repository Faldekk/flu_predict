"""Przedziały z wcześniejszych błędów OOS dostępnych przed datą prognozy."""

import numpy as np
import pandas as pd


def add_intervals(
    current: pd.DataFrame,
    previous: pd.DataFrame,
    minimum: int = 10,
    strategy: str = "pooled",
) -> pd.DataFrame:
    if strategy not in ("pooled", "regime"):
        raise ValueError("Nieznana strategia kalibracji.")
    current = current.copy()
    current["calibration_strategy"] = strategy
    current["calibration_origins"] = 0
    current["lower90"], current["upper90"], current["calibration_n"] = np.nan, np.nan, 0
    if previous.empty:
        return current
    past_groups = dict(tuple(previous.groupby(["model", "disease", "horizon"])))
    groups = ["model", "disease", "horizon", "origin"]
    if strategy == "regime" and "regime" in current:
        groups.append("regime")
    for key, indices in current.groupby(groups).groups.items():
        model, disease, horizon, origin = key[:4]
        past = past_groups.get((model, disease, horizon), previous.iloc[:0])
        past = past[past.target_date < origin]
        past = past[np.isfinite(past.target) & np.isfinite(past.prediction)]
        if strategy == "regime" and "regime" in current and "regime" in past:
            regime = current.loc[indices[0], "regime"]
            same_regime = past[past.regime == regime]
            if len(same_regime) >= minimum and same_regime.origin.nunique() >= 3:
                past = same_regime
                current.loc[indices, "calibration_strategy"] = "regime"
            else:
                current.loc[indices, "calibration_strategy"] = "pooled_fallback"
        n = len(past)
        origins = past.origin.nunique() if "origin" in past else 0
        current.loc[indices, "calibration_origins"] = origins
        if strategy == "regime" and origins < 3:
            continue
        current.loc[indices, "calibration_n"] = n
        if n < minimum:
            continue
        residual = np.abs(np.log1p(past.target) - np.log1p(past.prediction))
        rank = int(np.ceil((n + 1) * 0.9))
        if rank > n:
            continue
        width = np.sort(residual)[rank - 1]
        log = np.log1p(current.loc[indices, "prediction"])
        current.loc[indices, "lower90"] = np.maximum(
            0, np.expm1(np.maximum(-20, log - width))
        )
        current.loc[indices, "upper90"] = np.expm1(np.minimum(20, log + width))
    return current
