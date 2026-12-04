"""Metryki liczone w jednostkach zgłoszonych przypadków na 100 tys."""

import numpy as np
import pandas as pd


def metrics(frame: pd.DataFrame) -> dict:
    valid = np.isfinite(frame.target) & np.isfinite(frame.prediction)
    observed = frame.loc[valid, "target"].to_numpy(float)
    predicted = frame.loc[valid, "prediction"].to_numpy(float)
    if not len(observed):
        return {
            "samples": 0,
            **{k: np.nan for k in ("MAE", "RMSE", "WAPE", "MASE", "bias")},
        }
    error = predicted - observed
    scale = (
        frame.loc[valid, "mase_scale"].to_numpy(float)
        if "mase_scale" in frame
        else np.full(len(error), np.nan)
    )
    scaled = np.isfinite(scale) & (scale > 0)
    result = {
        "samples": len(error),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "WAPE": float(np.abs(error).sum() / observed.sum())
        if observed.sum() > 0
        else np.nan,
        "MASE": float(np.mean(np.abs(error[scaled]) / scale[scaled]))
        if scaled.any()
        else np.nan,
        "MASE_samples": int(scaled.sum()),
    }
    if {"lower90", "upper90"}.issubset(frame):
        lower, upper = frame.loc[valid, ["lower90", "upper90"]].to_numpy(float).T
        available = np.isfinite(lower) & np.isfinite(upper)
        result["interval_samples"] = int(available.sum())
        if available.any():
            y, p, lo, hi = (
                observed[available],
                predicted[available],
                lower[available],
                upper[available],
            )
            score = hi - lo + 20 * np.maximum(lo - y, 0) + 20 * np.maximum(y - hi, 0)
            result.update(
                coverage90=float(np.mean((lo <= y) & (y <= hi))),
                mean_interval_width=float(np.mean(hi - lo)),
                WIS90=float(np.mean((0.5 * np.abs(y - p) + 0.05 * score) / 1.5)),
            )
    return result


def peak_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Błąd maksimum ośmiotygodniowego okna, nie dowód szczytu całego sezonu."""
    rows = []
    for key, group in frame.groupby(["model", "fold", "disease", "region", "origin"]):
        if (
            set(group.horizon) != set(range(1, 9))
            or not np.isfinite(group[["target", "prediction"]]).all().all()
        ):
            continue
        actual = group.loc[group.target.idxmax()]
        predicted = group.loc[group.prediction.idxmax()]
        rows.append(
            dict(
                zip(["model", "fold", "disease", "region", "origin"], key),
                peak_timing_error_weeks=int(predicted.horizon - actual.horizon),
                peak_magnitude_error=float(predicted.prediction - actual.target),
                actual_peak_boundary=bool(actual.horizon in (1, 8)),
                predicted_peak_boundary=bool(predicted.horizon in (1, 8)),
            )
        )
    return pd.DataFrame(rows)
