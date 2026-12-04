"""Ostrożny wybór choroba/horyzont z wcześniejszych wyników walidacji."""

import numpy as np
import pandas as pd

COMPLEXITY = {
    "persistence": 0,
    "seasonal": 1,
    "ridge": 2,
    "sir": 3,
    "seir": 4,
    "sirs": 4,
    "seirs": 5,
    "sarima": 5,
    "hgb": 6,
    "lightgbm": 7,
    "hybrid_ridge": 8,
    "hybrid_hgb": 9,
}


def common_observations(predictions: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Nieobecna opcjonalna biblioteka nie usuwa całego porównania."""
    available = predictions.groupby("model").prediction.apply(
        lambda x: np.isfinite(x).any()
    )
    active = available[available].index.tolist()
    keys = ["fold", "disease", "region", "origin", "target_date", "horizon"]
    valid = predictions[predictions.model.isin(active)].copy()
    valid["valid"] = np.isfinite(valid.target) & np.isfinite(valid.prediction)
    counts = valid.groupby(keys).agg(
        models=("model", "nunique"), complete=("valid", "all")
    )
    shared = counts[(counts.models == len(active)) & counts.complete].index
    index = pd.MultiIndex.from_frame(predictions[keys])
    return predictions[
        index.isin(shared) & predictions.model.isin(active)
    ].copy(), active


def choose_models(predictions: pd.DataFrame, minimum_improvement: float = 0.05) -> dict:
    shared, active = common_observations(predictions)
    choices = []
    for (disease, horizon), group in shared.groupby(["disease", "horizon"]):
        group = group.assign(error=(group.prediction - group.target).abs())
        scores = group.groupby("model").error.mean().sort_values()
        if "persistence" not in scores:
            raise ValueError("Wybór auto wymaga benchmarku persistence.")
        selected = "persistence"
        reason = "Brak stabilnej przewagi nad prostszym modelem."
        for candidate in sorted(scores.index, key=lambda x: COMPLEXITY[x]):
            if candidate == selected:
                continue
            pair = (
                group[group.model.isin([selected, candidate])]
                .groupby(["fold", "model"])
                .error.mean()
                .unstack()
            )
            wins = pair[candidate] < pair[selected]
            adequate = len(pair) >= 3 and wins.mean() >= 2 / 3
            if adequate and scores[candidate] < scores[selected] * (
                1 - minimum_improvement
            ):
                interval_rows = group[
                    (group.model == candidate) & group.lower90.notna()
                ]
                coverage = (
                    (interval_rows.target >= interval_rows.lower90)
                    & (interval_rows.target <= interval_rows.upper90)
                ).mean()
                if len(interval_rows) >= 32 and coverage < 0.70:
                    continue
                selected, reason = (
                    candidate,
                    "Przewaga >=5% i wygrana w co najmniej 2/3 okien; kontrola pokrycia.",
                )
        choices.append(
            {
                "disease": disease,
                "horizon": int(horizon),
                "model": selected,
                "MAE": float(scores[selected]),
                "reason": reason,
            }
        )
    return {
        "schema_version": 2,
        "choices": choices,
        "active_models": active,
        "last_target_date": str(predictions.target_date.max().date()),
        "validation": "development: 2026 previously used for model selection",
        "minimum_improvement": minimum_improvement,
    }
