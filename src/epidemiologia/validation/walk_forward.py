"""Krocząca walidacja ze wspólnymi datami i oczyszczaniem etykiet treningowych."""

from dataclasses import dataclass
import time
import numpy as np
import pandas as pd
from ..features import build_samples
from ..models import create_model
from .calibration import add_intervals
from .metrics import metrics


@dataclass(frozen=True)
class Fold:
    number: int
    origin: pd.Timestamp
    training: pd.DataFrame
    testing: pd.DataFrame
    history: pd.DataFrame


def walk_forward(
    data: pd.DataFrame,
    folds: int = 4,
    step: int = 13,
    min_train_weeks: int = 52,
    sliding_weeks: int | None = None,
):
    """Jedna data wydania w foldzie. Żadna etykieta treningowa nie sięga origin."""
    if folds < 1 or step < 1 or min_train_weeks < 8:
        raise ValueError("Niepoprawne parametry walidacji.")
    samples = build_samples(data, include_future=True)
    if samples.empty:
        raise ValueError("Za mało historii do walidacji.")
    end = data.date.max() - pd.Timedelta(weeks=8)
    start = end - pd.Timedelta(weeks=step * (folds - 1))
    if start < data.date.min() + pd.Timedelta(weeks=min_train_weeks):
        raise ValueError("Za mało historii dla żądanej liczby foldów.")
    for number in range(folds):
        origin = start + pd.Timedelta(weeks=step * number)
        history = data[data.date <= origin].copy()
        training = samples[
            (samples.target_date < origin) & np.isfinite(samples.target)
        ].copy()
        if sliding_weeks is not None:
            lower = origin - pd.Timedelta(weeks=sliding_weeks)
            training = training[training.origin >= lower]
            history = history[history.date >= lower]
        testing = samples[samples.origin == origin].copy()
        if training.empty or testing.empty:
            raise ValueError(f"Puste okno walidacyjne {origin}.")
        if training.target_date.max() >= origin:
            raise ValueError("Przeciek etykiet treningowych.")
        yield Fold(number, origin, training, testing, history)


def run_validation(
    data,
    names,
    folds=4,
    step=13,
    min_train_weeks=52,
    sliding_weeks=None,
    parameters=None,
    checkpoint=None,
):
    predictions, diagnostics, losses = [], [], []
    parameters = parameters or {}
    for fold in walk_forward(data, folds, step, min_train_weeks, sliding_weeks):
        print(f"Okno {fold.number + 1}/{folds}: {fold.origin.date()}", flush=True)
        for name in names:
            print(f"  Model: {name}", flush=True)
            started = time.perf_counter()
            output = fold.testing[
                ["disease", "region", "origin", "target_date", "horizon", "target"]
            ].copy()
            output["regime"] = np.select(
                [fold.testing.change3 > 0.04, fold.testing.change3 < -0.04],
                ["rising", "falling"],
                default="stable",
            )
            output["fold"], output["model"] = fold.number, name
            output["season"] = output.target_date.map(
                lambda d: (
                    f"{d.year if d.month >= 7 else d.year - 1}/{d.year + 1 if d.month >= 7 else d.year}"
                )
            )
            scales = {}
            for key, group in fold.history.groupby(["disease", "region"]):
                values = group.set_index("date").incidence.sort_index().asfreq("W-MON")
                scales[key] = values.diff(52).abs().mean()
            output["mase_scale"] = [
                scales.get(k, np.nan) for k in zip(output.disease, output.region)
            ]
            try:
                model = create_model(name, **parameters.get(name, {})).fit(
                    fold.training, fold.history
                )
                output["prediction"] = model.predict(fold.testing)
                output["prediction"] = output.prediction.where(
                    np.isfinite(output.prediction) & (output.prediction >= 0)
                )
                diagnostics.extend(
                    {"model": name, "fold": fold.number, **row}
                    for row in getattr(model, "diagnostics", [])
                )
                if name in ("hgb", "ridge", "lightgbm", "persistence", "seasonal"):
                    fitted = fold.training.copy()
                    fitted["prediction"] = model.predict(fold.training)
                    for disease, group in fitted.groupby("disease"):
                        valid = output[output.disease == disease]
                        train_loss, valid_loss = (
                            metrics(group)["MAE"],
                            metrics(valid)["MAE"],
                        )
                        losses.append(
                            {
                                "model": name,
                                "fold": fold.number,
                                "disease": disease,
                                "train_MAE": train_loss,
                                "validation_MAE": valid_loss,
                                "generalization_gap": valid_loss - train_loss,
                                "training_rows": len(group),
                                "origin": fold.origin,
                            }
                        )
            except (
                ValueError,
                RuntimeError,
                ImportError,
                np.linalg.LinAlgError,
            ) as error:
                output["prediction"] = np.nan
                diagnostics.append(
                    {
                        "model": name,
                        "fold": fold.number,
                        "status": "failed",
                        "reason": str(error),
                    }
                )
            output["runtime_seconds"] = time.perf_counter() - started
            previous = (
                pd.concat(predictions, ignore_index=True)
                if predictions
                else pd.DataFrame()
            )
            output = add_intervals(output, previous)
            predictions.append(output)
        if checkpoint is not None:
            checkpoint(
                pd.concat(predictions, ignore_index=True),
                pd.DataFrame(diagnostics),
                pd.DataFrame(losses),
            )
    return (
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(diagnostics),
        pd.DataFrame(losses),
    )
