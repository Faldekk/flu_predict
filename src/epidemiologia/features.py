"""Przygotowanie próbek z zachowaniem kolejności czasowej."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

LAGS = 8
HORIZONS = tuple(range(1, 9))

NUMERIC_FEATURES = [f"log_lag{lag}" for lag in range(LAGS)] + [
    "mean4",
    "mean8",
    "std4",
    "change1",
    "change3",
    "seasonal_log",
    "target_sin",
    "target_cos",
    "horizon",
    "missing_lags",
]


def build_samples(
    data: pd.DataFrame,
    horizons: Iterable[int] = HORIZONS,
    include_future: bool = False,
) -> pd.DataFrame:
    """Tworzy jedną próbkę dla choroby, regionu, początku i horyzontu."""
    rows = []
    horizons = tuple(horizons)
    if not horizons or any(int(horizon) != horizon or not 1 <= horizon <= 8 for horizon in horizons):
        raise ValueError("Horyzonty muszą być liczbami całkowitymi od 1 do 8.")

    for (disease, region), observations in data.groupby(["disease", "region"], sort=True):
        series = observations.set_index("date")["incidence"]
        series = series.sort_index().asfreq("W-MON")

        for origin in series.index[LAGS - 1:]:
            history = series.loc[:origin].tail(LAGS).to_numpy(float)
            observed = np.isfinite(history)

            if len(history) != LAGS or not observed[-1] or observed.sum() < 4:
                continue

            missing_lags = int((~observed).sum())
            # Uzupełniamy tylko wejścia, korzystając z tego samego okna historii.
            median_level = np.median(history[observed])
            history = np.where(observed, history, median_level)

            for horizon in horizons:
                target_date = origin + pd.Timedelta(weeks=int(horizon))
                target = series.get(target_date, np.nan)
                if not include_future and not np.isfinite(target):
                    continue

                log_history = np.log1p(history)
                sample = {
                    "disease": disease,
                    "region": region,
                    "origin": origin,
                    "target_date": target_date,
                    "horizon": int(horizon),
                    "target": float(target),
                    "level": float(history[-1]),
                    "persistence": float(history[-1]),
                    "missing_lags": missing_lags,
                }

                seasonal_date = target_date - pd.Timedelta(weeks=52)
                seasonal_level = np.nan
                if seasonal_date <= origin:
                    seasonal_level = series.get(seasonal_date, np.nan)
                if not np.isfinite(seasonal_level):
                    seasonal_level = history[-1]
                sample["seasonal"] = float(seasonal_level)

                for lag in range(LAGS):
                    sample[f"log_lag{lag}"] = log_history[-lag - 1]

                sample["mean4"] = np.log1p(history[-4:].mean())
                sample["mean8"] = np.log1p(history.mean())
                sample["std4"] = log_history[-4:].std()
                sample["change1"] = log_history[-1] - log_history[-2]
                sample["change3"] = (log_history[-1] - log_history[-4]) / 3
                sample["seasonal_log"] = np.log1p(sample["seasonal"])

                phase = 2 * np.pi * (target_date.day_of_year - 1) / 365.2425
                sample["target_sin"] = np.sin(phase)
                sample["target_cos"] = np.cos(phase)
                rows.append(sample)

    return pd.DataFrame(rows)


def feature_matrix(samples: pd.DataFrame) -> pd.DataFrame:
    """Zwraca cechy liczbowe i kodowanie choroby oraz województwa."""
    numeric = samples[NUMERIC_FEATURES].copy()
    regions = pd.get_dummies(samples["region"], prefix="region", dtype=float)
    diseases = pd.get_dummies(samples["disease"], prefix="disease", dtype=float)
    return pd.concat([numeric, regions, diseases], axis=1)
