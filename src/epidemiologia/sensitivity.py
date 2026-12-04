"""Analiza scenariuszy nieidentyfikowalnych parametrów przedziałowych."""

from importlib.resources import files
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import OUTPUT, atomic_write
from .features import build_samples
from .models.compartmental import (
    CompartmentalModel,
    CONFIG_FILES,
    biology_for,
    simulate,
)


def sensitivity(data, kind="seirs", disease="Grypa", region="ŁÓDZKIE", output=None):
    output = Path(output or OUTPUT / "v2")
    subset = data[(data.disease == disease) & (data.region == region)].copy()
    if subset.empty:
        raise ValueError("Nieznana choroba lub województwo.")
    training = build_samples(subset)
    future = build_samples(subset, include_future=True)
    future = future[future.origin == subset.date.max()]
    config = json.loads(
        files("epidemiologia.configs")
        .joinpath(CONFIG_FILES[disease])
        .read_text(encoding="utf-8")
    )
    rows = []
    for parameter, values in config["sensitivity"].items():
        for value in values:
            model = CompartmentalModel(kind=kind, overrides={parameter: value}).fit(
                training, subset
            )
            prediction = model.predict(future)
            for horizon, predicted in zip(future.horizon, prediction):
                diagnostic = model.diagnostics[0] if model.diagnostics else {}
                rows.append(
                    {
                        "model": kind,
                        "disease": disease,
                        "region": region,
                        "parameter": parameter,
                        "value": value,
                        "horizon": horizon,
                        "prediction": predicted,
                        "status": diagnostic.get("status"),
                        "jacobian_condition": diagnostic.get("jacobian_condition"),
                        "cost": diagnostic.get("cost"),
                    }
                )
    result = pd.DataFrame(rows)
    atomic_write(
        output / "sensitivity_analysis.csv", result.to_csv(index=False).encode("utf-8")
    )
    base = CompartmentalModel(kind=kind).fit(training, subset)
    base.predict(future)
    if hasattr(base, "last_states"):
        states = pd.DataFrame(base.last_states[:4].T, columns=["S", "E", "I", "R"])
        states["week"] = np.arange(len(states))
        atomic_write(
            output / "compartments.csv", states.to_csv(index=False).encode("utf-8")
        )
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        states.plot(x="week", y=["S", "E", "I", "R"], ax=axes[0])
        axes[0].set_ylabel("Frakcja populacji")
        for (parameter, value), group in result.groupby(["parameter", "value"]):
            axes[1].plot(group.horizon, group.prediction, label=f"{parameter}={value}")
        axes[1].set_xlabel("Horyzont tygodniowy")
        axes[1].set_ylabel("Zapadalność /100k")
        axes[1].legend(fontsize=5)
        fig.tight_layout()
        fig.savefig(output / "sensitivity.png", dpi=140)
        plt.close(fig)
    print(
        result.groupby(["parameter", "value"]).prediction.agg(["min", "max"]).round(3)
    )
    return result
