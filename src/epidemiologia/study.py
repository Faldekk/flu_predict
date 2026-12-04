"""Gęstsza ocena historyczna oraz sekwencyjna ocena selektora i kalibracji."""

from pathlib import Path
import numpy as np
import pandas as pd
from .data import OUTPUT, atomic_write
from .experiments import benchmark, summarize, write_json, experiment_metadata
from .validation.selection import choose_models, common_observations
from .validation.calibration import add_intervals


def sequential_auto(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wybór choroba/horyzont wyłącznie z zakończonych celów wcześniejszych okien."""
    rows, decisions = [], []
    for origin in sorted(predictions.origin.unique()):
        previous = predictions[
            (predictions.origin < origin) & (predictions.target_date < origin)
        ].copy()
        current = predictions[predictions.origin == origin]
        if previous.empty:
            choices = {}
        else:
            selected = choose_models(previous)
            choices = {
                (x["disease"], x["horizon"]): x["model"] for x in selected["choices"]
            }
        for (disease, horizon), group in current.groupby(["disease", "horizon"]):
            chosen = choices.get((disease, horizon), "persistence")
            selected = group[group.model == chosen].copy()
            if selected.empty:
                raise ValueError(f"Brak prognozy wybranego modelu {chosen}.")
            selected["selected_model"] = chosen
            selected["model"] = "auto"
            selected["selection_last_target"] = (
                previous.target_date.max() if not previous.empty else pd.NaT
            )
            rows.append(selected)
            decisions.append(
                {
                    "origin": origin,
                    "disease": disease,
                    "horizon": horizon,
                    "selected_model": chosen,
                    "previous_windows": previous.fold.nunique(),
                    "selection_last_target": previous.target_date.max()
                    if not previous.empty
                    else pd.NaT,
                }
            )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(decisions)


def recalibrate(predictions: pd.DataFrame, strategy: str) -> pd.DataFrame:
    rows = []
    for origin in sorted(predictions.origin.unique()):
        current = (
            predictions[predictions.origin == origin].copy().reset_index(drop=True)
        )
        previous = predictions[
            (predictions.origin < origin) & (predictions.target_date < origin)
        ]
        rows.append(add_intervals(current, previous, strategy=strategy))
    return pd.concat(rows, ignore_index=True)


def interval_comparison(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Porównaj strategie na tych samych celach i zaznacz spokojne/duże wartości.

    High activity to retrospektywny górny kwintyl choroby i sezonu w ocenianym
    zbiorze. Etykieta służy wyłącznie do diagnostyki, nigdy do kalibracji.
    """
    pooled, adaptive = (
        recalibrate(predictions, "pooled"),
        recalibrate(predictions, "regime"),
    )
    eligible = pooled.lower90.notna().to_numpy() & adaptive.lower90.notna().to_numpy()
    reports = []
    detailed = []
    reference = predictions.drop_duplicates(["disease", "region", "target_date"])
    thresholds = reference.groupby(["disease", "season"]).target.quantile(0.8)
    for strategy, frame in (("pooled", pooled), ("regime", adaptive)):
        frame = frame.copy()
        frame["interval_strategy"] = strategy
        frame["shared_interval"] = eligible
        limits = pd.MultiIndex.from_frame(frame[["disease", "season"]])
        frame["activity"] = np.where(
            frame.target.to_numpy() >= thresholds.reindex(limits).to_numpy(),
            "high",
            "ordinary",
        )
        evaluated = frame[eligible]
        reports.append(
            summarize(evaluated, ["model", "disease", "activity", "interval_strategy"])
        )
        detailed.append(frame)
    return pd.concat(reports, ignore_index=True), pd.concat(detailed, ignore_index=True)


def study(
    data: pd.DataFrame, folds: int = 23, step: int = 4, output: Path | None = None
):
    output = Path(output or OUTPUT / "study")
    names = ["persistence", "seasonal", "ridge", "hgb", "lightgbm", "sarima"]
    _, predictions = benchmark(data, names, folds=folds, step=step, output=output)
    return analyze_study(predictions, output)


def analyze_study(predictions: pd.DataFrame, output: Path):
    """Stała pula pięciu modeli pozwala zachować pierwszą zimę mimo braku SARIMA.

    SARIMA pozostaje w dodatkowym benchmarku, ale wymaga dłuższej historii.
    Doboru tej puli nie uzależniamy od błędu na ocenianych oknach.
    """
    candidates = predictions[
        predictions.model.isin(["persistence", "seasonal", "ridge", "hgb", "lightgbm"])
    ].copy()
    selection = choose_models(candidates)
    selection["candidate_pool"] = [
        "persistence",
        "seasonal",
        "ridge",
        "hgb",
        "lightgbm",
    ]
    write_json(output / "model_selection.json", selection)
    auto, decisions = sequential_auto(candidates)
    combined = pd.concat([candidates, auto], ignore_index=True)
    shared, _ = common_observations(combined)
    comparison = summarize(shared, ["model", "disease"])
    intervals, interval_predictions = interval_comparison(candidates)
    for filename, frame in {
        "sequential_auto.csv": comparison,
        "study_predictions.csv": shared,
        "auto_decisions.csv": decisions,
        "auto_predictions.csv": auto,
        "interval_strategies.csv": intervals,
        "interval_predictions.csv": interval_predictions,
    }.items():
        atomic_write(output / filename, frame.to_csv(index=False).encode("utf-8"))
    print("Ocena sekwencyjna auto (pięć stałych kandydatów, wspólne obserwacje):")
    print(comparison.round(4).to_string(index=False))
    print("Strategii przedziałów nie podmieniono automatycznie po obejrzeniu wyników.")
    return comparison


def freeze(data: pd.DataFrame, output: Path | None = None):
    """Zachowaj protokół i migawkę danych bez nadpisywania wcześniejszego zamrożenia."""
    import hashlib
    from .models import create_model

    output = Path(output or OUTPUT / "study")
    names = ["persistence", "seasonal", "ridge", "hgb", "lightgbm", "sarima"]
    metadata = experiment_metadata(
        data,
        {
            "models": {n: create_model(n).configuration() for n in names},
            "selection": "5% improvement, >=2/3 windows, >=3 past windows",
            "interval_strategy": "pooled",
            "regime": "experimental only",
        },
    )
    identifier = metadata["source_sha256"][:12] + "_" + metadata["data_sha256"][:12]
    path = output / "frozen" / identifier
    if not path.with_suffix(".json").exists():
        content = data.to_csv(index=False).encode("utf-8")
        metadata["snapshot_sha256"] = hashlib.sha256(content).hexdigest()
        atomic_write(path.with_suffix(".csv"), content)
        write_json(path.with_suffix(".json"), metadata)
    print(f"Zamrożono protokół: {path.name}")
    return path


def calibrate(data: pd.DataFrame, output: Path | None = None):
    """Przelicz bank OOS na aktualnym snapshotcie po rewizjach źródła."""
    import json
    from .validation.walk_forward import run_validation

    output = Path(output or OUTPUT / "study")
    selection_path = output / "model_selection.json"
    if selection_path.exists():
        selected = json.loads(selection_path.read_text(encoding="utf-8"))
        names = sorted({row["model"] for row in selected["choices"]})
    else:
        names = ["persistence", "seasonal", "ridge", "hgb", "lightgbm"]
    metadata = experiment_metadata(
        data,
        {
            "models": names,
            "folds": 6,
            "step": 8,
            "purpose": "OOS calibration on current data vintage",
        },
    )
    predictions, _, _ = run_validation(data, names, folds=6, step=8)
    atomic_write(
        output / "current_calibration_predictions.csv",
        predictions.to_csv(index=False).encode("utf-8"),
    )
    write_json(output / "current_calibration_metadata.json", metadata)
    print("Bank kalibracji przeliczony na aktualnym snapshotcie.")
    return predictions
