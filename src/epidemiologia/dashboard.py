"""Samowystarczalny lokalny dashboard; dane są osadzone w HTML, bez usług sieciowych."""

from importlib.resources import files
import json
from pathlib import Path
import pandas as pd
from .data import OUTPUT, atomic_write


def dashboard(data: pd.DataFrame, output: Path | None = None) -> Path:
    output = Path(output or OUTPUT / "study")

    def records(path, columns=None):
        if not path.exists():
            return []
        frame = pd.read_csv(path)
        if columns:
            frame = frame[[c for c in columns if c in frame]]
        return json.loads(frame.to_json(orient="records", date_format="iso"))

    payload = {
        "history": json.loads(
            data[["disease", "region", "date", "incidence"]].to_json(
                orient="records", date_format="iso"
            )
        ),
        "metrics": records(output / "sequential_auto.csv"),
        "predictions": records(
            output / "benchmark_predictions.csv",
            [
                "model",
                "disease",
                "region",
                "origin",
                "target_date",
                "horizon",
                "target",
                "prediction",
                "lower90",
                "upper90",
            ],
        ),
        "auto": records(output / "auto_predictions.csv"),
        "forecast": records(output / "forecast.csv"),
        "intervals": records(output / "interval_strategies.csv"),
    }
    if (output / "benchmark_predictions.csv").exists() and (
        output / "auto_predictions.csv"
    ).exists():
        from .validation.selection import common_observations

        raw = pd.read_csv(
            output / "benchmark_predictions.csv",
            parse_dates=["origin", "target_date"],
            low_memory=False,
        )
        auto = pd.read_csv(
            output / "auto_predictions.csv",
            parse_dates=["origin", "target_date"],
            low_memory=False,
        )
        shared, _ = common_observations(pd.concat([raw, auto], ignore_index=True))
        for key, frame in (
            ("auto", shared[shared.model == "auto"]),
            ("predictions", shared[shared.model != "auto"]),
        ):
            serialized = frame.to_json(orient="records", date_format="iso")
            payload[key] = json.loads(serialized)
    if (output / "study_predictions.csv").exists():
        shared = pd.read_csv(
            output / "study_predictions.csv",
            parse_dates=["origin", "target_date"],
            low_memory=False,
        )
        for key, frame in (
            ("auto", shared[shared.model == "auto"]),
            ("predictions", shared[shared.model != "auto"]),
        ):
            payload[key] = json.loads(
                frame.to_json(orient="records", date_format="iso")
            )
    historical = pd.DataFrame(payload["predictions"])
    if not historical.empty:
        history = historical[["disease", "region", "target_date", "target"]].dropna(
            subset=["target"]
        )
        history = history.drop_duplicates(["disease", "region", "target_date"])
        history = history.rename(columns={"target_date": "date", "target": "incidence"})
        payload["benchmark_history"] = json.loads(
            history.to_json(orient="records", date_format="iso")
        )
    else:
        payload["benchmark_history"] = []
    template = (
        files("epidemiologia.web")
        .joinpath("dashboard.html")
        .read_text(encoding="utf-8")
    )
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace(
        "<", chr(92) + "u003c"
    )
    path = output / "dashboard.html"
    atomic_write(
        path, template.replace("__EPIDEMIC_DATA__", serialized).encode("utf-8")
    )
    print(f"Dashboard: {path}")
    return path
