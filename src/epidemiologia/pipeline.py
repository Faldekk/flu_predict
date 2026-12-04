"""Trening wspólnego modelu, prognozy i ocena na danych historycznych."""

import hashlib
import json

import numpy as np
import pandas as pd

from .data import (
    REGIONS,
    require_complete_panel,
    DISEASES,
    OUTPUT,
    PROCESSED_FILE,
    atomic_write,
    download,
    load,
)
from .features import HORIZONS, build_samples
from .models import EpidemicModel


def prepare_data(as_of: str | None = None) -> pd.DataFrame:
    if not PROCESSED_FILE.exists():
        print("Pobieranie danych e-Zdrowie...", flush=True)
        download()

    data = load()
    if as_of:
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff):
            raise ValueError("Niepoprawna data --as-of.")
        data = data[data["date"] <= cutoff].copy()

    if data.empty:
        raise ValueError("Brak obserwacji do wskazanej daty.")
    return data


def evaluate(samples: pd.DataFrame, prediction: np.ndarray) -> dict:
    errors = np.asarray(prediction) - samples["target"].to_numpy()
    absolute_errors = np.abs(errors)
    total_observed = samples["target"].sum()

    weighted_percentage_error = None
    if total_observed > 0:
        weighted_percentage_error = float(absolute_errors.sum() / total_observed)

    return {
        "MAE": float(absolute_errors.mean()),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "bias": float(errors.mean()),
        "WAPE": weighted_percentage_error,
        "samples": len(samples),
    }


def split_before(samples: pd.DataFrame, cutoff: pd.Timestamp) -> tuple:
    """W treningu zostawia tylko etykiety wcześniejsze od początku oceny."""
    training = samples[samples["target_date"] < cutoff]
    validation = samples[samples["origin"] >= cutoff]

    if training.empty or validation.empty:
        raise ValueError("Za mało historii do wskazanego podziału czasowego.")
    if training["target_date"].max() >= validation["origin"].min():
        raise ValueError("Przedziały treningowe i walidacyjne nakładają się.")
    return training, validation


def calibration_widths(samples: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series:
    training, validation = split_before(samples, cutoff)
    calibration_model = EpidemicModel().fit(training)
    prediction = calibration_model.predict(validation)

    observed_log = np.log1p(validation["target"].to_numpy())
    predicted_log = np.log1p(prediction)

    residuals = validation[["disease", "horizon"]].copy()
    residuals["error"] = np.abs(observed_log - predicted_log)
    return residuals.groupby(["disease", "horizon"])["error"].quantile(
        0.9,
        interpolation="higher",
    )


def prediction_intervals(
    samples: pd.DataFrame,
    prediction: np.ndarray,
    widths: pd.Series,
) -> tuple:
    keys = pd.MultiIndex.from_frame(samples[["disease", "horizon"]])
    selected_widths = widths.reindex(keys).to_numpy()

    if not np.isfinite(selected_widths).all():
        raise ValueError("Brak kalibracji dla części chorób lub horyzontów.")

    predicted_log = np.log1p(prediction)
    lower_log = np.maximum(-20, predicted_log - selected_widths)
    upper_log = np.minimum(20, predicted_log + selected_widths)

    lower = np.maximum(0, np.expm1(lower_log))
    upper = np.expm1(upper_log)
    return lower, upper


def forecast(as_of: str | None = None, region: str | None = None) -> pd.DataFrame:
    data = prepare_data(as_of)
    require_complete_panel(data)
    if region and region.upper() not in set(data["region"]):
        raise ValueError(f"Nieznane województwo {region}.")

    samples = build_samples(data)
    if samples.empty:
        raise ValueError("Potrzeba co najmniej kilkunastu tygodni obserwacji.")

    latest_observation = data["date"].max()
    calibration_start = latest_observation - pd.Timedelta(weeks=16)
    widths = calibration_widths(samples, calibration_start)
    model = EpidemicModel().fit(samples)

    future = build_samples(data, include_future=True)
    future = future[future["origin"] == latest_observation].copy()

    expected_rows = len(DISEASES) * len(REGIONS) * len(HORIZONS)
    if len(future) != expected_rows:
        raise ValueError(
            "Brak aktualnych wejść dla części regionów. Sprawdź manifest danych."
        )

    prediction = model.predict(future)
    lower, upper = prediction_intervals(future, prediction, widths)
    columns = ["disease", "region", "origin", "target_date", "horizon", "missing_lags"]

    result = future[columns].copy()
    result["prediction"] = prediction
    result["lower90"] = lower
    result["upper90"] = upper
    result["unit"] = "reported_cases_per_100k"
    result["model"] = "HistGradientBoostingRegressor_joint"

    atomic_write(OUTPUT / "forecast.csv", result.to_csv(index=False).encode("utf-8"))
    peak_rows = result.groupby(["disease", "region"])["prediction"].idxmax()
    peaks = result.loc[peak_rows]
    atomic_write(OUTPUT / "peaks.csv", peaks.to_csv(index=False).encode("utf-8"))

    metadata = {
        "model": "HistGradientBoostingRegressor",
        "one_joint_estimator": True,
        "diseases": list(DISEASES),
        "training_rows": len(samples),
        "last_observation": str(latest_observation.date()),
        "calibration_start": str(calibration_start.date()),
        "data_sha256": hashlib.sha256(PROCESSED_FILE.read_bytes()).hexdigest(),
        "parameters": model.estimator.get_params(),
        "note": "Przedziały 90% są empiryczne. Model punktowy korzysta z całej dostępnej historii.",
    }
    atomic_write(
        OUTPUT / "model.json",
        json.dumps(metadata, indent=2, ensure_ascii=False).encode("utf-8"),
    )

    if region:
        displayed = result[result["region"] == region.upper()]
    else:
        displayed = result[result["horizon"] == 1]

    print(f"Model dla {len(DISEASES)} chorób i {data['region'].nunique()} województw.")
    print(f"Ostatnia obserwacja: {latest_observation.date()}.")
    display_columns = [
        "disease",
        "region",
        "target_date",
        "prediction",
        "lower90",
        "upper90",
    ]
    print(
        displayed[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )
    print(f"Zapisano {len(result)} prognozy w reports/forecast.csv.")
    return result


def backtest() -> pd.DataFrame:
    samples = build_samples(prepare_data())
    training, testing = split_before(samples, pd.Timestamp("2026-01-01"))

    model = EpidemicModel().fit(training)
    prediction = model.predict(testing)

    widths = calibration_widths(training, pd.Timestamp("2025-09-01"))
    lower, upper = prediction_intervals(testing, prediction, widths)

    detail_columns = ["disease", "region", "origin", "target_date", "horizon", "target"]
    details = testing[detail_columns].copy()
    details["prediction"] = prediction
    details["lower90"] = lower
    details["upper90"] = upper

    metric_rows = []
    for disease in DISEASES:
        disease_mask = testing["disease"].eq(disease).to_numpy()
        observed = testing[disease_mask]

        forecasts = {
            "persistence": observed["persistence"].to_numpy(),
            "seasonal": observed["seasonal"].to_numpy(),
            "single_boost15": prediction[disease_mask],
        }
        for name, values in forecasts.items():
            row = {"disease": disease, "model": name}
            row.update(evaluate(observed, values))

            if name == "single_boost15":
                within_interval = (observed["target"] >= lower[disease_mask]) & (
                    observed["target"] <= upper[disease_mask]
                )
                row["interval90_coverage"] = float(within_interval.mean())
            metric_rows.append(row)

    horizon_rows = []
    for (disease, horizon), group in details.groupby(["disease", "horizon"]):
        row = {"disease": disease, "horizon": int(horizon)}
        row.update(evaluate(group, group["prediction"].to_numpy()))
        horizon_rows.append(row)

    summary = pd.DataFrame(metric_rows)
    horizon_metrics = pd.DataFrame(horizon_rows)
    exports = {
        "backtest.csv": summary,
        "backtest_predictions.csv": details,
        "backtest_horizons.csv": horizon_metrics,
    }
    for filename, frame in exports.items():
        atomic_write(OUTPUT / filename, frame.to_csv(index=False).encode("utf-8"))

    print(summary.round(4).to_string(index=False))
    print("Model wybrano po analizie wyników 2026. To ocena rozwojowa.")
    return summary
