"""Budowanie samowystarczalnego dashboardu z wyników zapisanych w projekcie."""

from importlib.resources import files
import json
from pathlib import Path

import pandas as pd

from .data import OUTPUT, DATA, atomic_write
from .validation.selection import common_observations

RESULT_COLUMNS = [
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
    "selected_model",
    "calibration_n",
]


def _read_report(path: Path) -> pd.DataFrame:
    """Puste raporty i brak raportu są poprawnym stanem interfejsu."""
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _records(frame: pd.DataFrame, columns: list[str] | None = None) -> list[dict]:
    if columns is not None:
        frame = frame[[column for column in columns if column in frame]]
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def dashboard(data: pd.DataFrame, output: Path | None = None) -> Path:
    """Osadza dane i zasoby aplikacji w jednym pliku działającym offline."""
    output = Path(output or OUTPUT / "study")
    shared_path = output / "study_predictions.csv"
    if shared_path.exists():
        shared = _read_report(shared_path)
    else:
        parts = [
            _read_report(output / name)
            for name in ("benchmark_predictions.csv", "auto_predictions.csv")
        ]
        parts = [frame for frame in parts if not frame.empty]
        shared = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if not shared.empty:
            shared, _ = common_observations(shared)

    if shared.empty:
        predictions, auto, benchmark_history = [], [], []
    else:
        predictions = _records(shared[shared.model != "auto"], RESULT_COLUMNS)
        auto = _records(shared[shared.model == "auto"], RESULT_COLUMNS)
        history = shared[["disease", "region", "target_date", "target"]].dropna(
            subset=["target"]
        )
        history = history.drop_duplicates(["disease", "region", "target_date"])
        history = history.rename(columns={"target_date": "date", "target": "incidence"})
        benchmark_history = _records(history)

    benchmark_cutoff = None
    metadata_path = output / "experiment_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        benchmark_cutoff = metadata.get("training_cutoff")

    forecast_metadata = {}
    if (output / "forecast_metadata.json").exists():
        forecast_metadata = json.loads(
            (output / "forecast_metadata.json").read_text(encoding="utf-8")
        )
    manifest = {}
    if (DATA / "manifest.json").exists():
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    payload = {
        "history": _records(data, ["disease", "region", "date", "incidence"]),
        "benchmark_history": benchmark_history,
        "predictions": predictions,
        "auto": auto,
        "forecast": _records(_read_report(output / "forecast.csv"), RESULT_COLUMNS),
        "model_forecasts": _records(
            _read_report(output / "model_forecasts.csv"), RESULT_COLUMNS
        ),
        "metrics": _records(_read_report(output / "sequential_auto.csv")),
        "intervals": _records(_read_report(output / "interval_strategies.csv")),
        "prospective": _records(
            _read_report(output / "prospective_predictions.csv"), RESULT_COLUMNS
        ),
        "metadata": {
            "source": "Centrum e-Zdrowia",
            "validation": "development",
            "data_cutoff": str(data.date.max().date()),
            "benchmark_cutoff": benchmark_cutoff,
            "forecast_cutoff": forecast_metadata.get("training_cutoff"),
            "forecast_created": forecast_metadata.get("created_utc"),
            "retrieved_at": manifest.get("retrieved_at_utc"),
            "selection_source": forecast_metadata.get("configuration", {}).get(
                "selection_source"
            ),
        },
    }
    resources = files("epidemiologia.web")
    template = resources.joinpath("dashboard.html").read_text(encoding="utf-8")
    script = resources.joinpath("dashboard.js").read_text(encoding="utf-8")
    if (
        template.count("__EPIDEMIC_SCRIPT__") != 1
        or template.count("__EPIDEMIC_DATA__") != 1
    ):
        raise ValueError("Szablon wymaga dokładnie jednego miejsca na dane i skrypt.")

    # Znaki '<' w danych nie mogą zamknąć elementu script z JSON-em.
    serialized = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    serialized = serialized.replace("<", chr(92) + "u003c")
    rendered = template.replace("__EPIDEMIC_DATA__", serialized).replace(
        "__EPIDEMIC_SCRIPT__", script
    )
    path = output / "dashboard.html"
    for page, filename in (
        ("overview", "dashboard.html"),
        ("trends", "forecasts.html"),
        ("models", "models.html"),
        ("history", "history.html"),
        ("uncertainty", "uncertainty.html"),
    ):
        atomic_write(
            output / filename, rendered.replace("__PAGE__", page).encode("utf-8")
        )
    atomic_write(
        output / "explanations.html",
        resources.joinpath("explanations.html").read_bytes(),
    )
    print(f"Dashboard: {path}")
    return path
