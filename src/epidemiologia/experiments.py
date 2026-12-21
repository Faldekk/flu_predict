"""Powtarzalne benchmarki i prognozy v2; wyniki oddzielone od starego pipeline."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import pandas as pd
from .data import OUTPUT, ROOT, DISEASES, REGIONS, require_complete_panel, atomic_write
from .features import build_samples
from .models import create_model
from .validation.walk_forward import run_validation
from .validation.metrics import metrics, peak_metrics
from .validation.selection import common_observations, choose_models
from .validation.calibration import add_intervals


def write_json(path: Path, value: dict | list) -> None:
    """Standardowy JSON bez NaN/Infinity."""

    def clean(item):
        if isinstance(item, dict):
            return {k: clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, (float, np.floating)):
            return float(item) if np.isfinite(item) else None
        if isinstance(item, np.integer):
            return int(item)
        return item

    atomic_write(
        Path(path),
        json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False).encode(
            "utf-8"
        ),
    )


def experiment_metadata(data: pd.DataFrame, configuration: dict) -> dict:
    """Hash danych rzeczywiście wykorzystanych, bez prywatnych ścieżek."""
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "lightgbm"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "diff", "--name-only", "HEAD"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        sha, dirty = None, None
    columns = ["disease", "region", "date", "incidence"]
    source_hash = hashlib.sha256()
    package_root = Path(__file__).resolve().parent
    for path in sorted(package_root.rglob("*")):
        if path.suffix in (".py", ".yaml"):
            source_hash.update(path.relative_to(package_root).as_posix().encode())
            source_hash.update(path.read_bytes())
    canonical = (
        data[columns].sort_values(columns[:3]).to_csv(index=False).encode("utf-8")
    )
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 2026,
        "configuration": configuration,
        "commit_sha": sha,
        "working_tree_modified": dirty,
        "data_sha256": hashlib.sha256(canonical).hexdigest(),
        "rows": len(data),
        "first_observation": str(data.date.min().date()),
        "training_cutoff": str(data.date.max().date()),
        "versions": versions,
        "source_sha256": source_hash.hexdigest(),
        "evaluation_status": "development; 2026 previously used in model selection",
        "vintage_warning": "Current retrospective snapshot, not historical publication vintages.",
    }


def summarize(shared: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    if shared.empty:
        return pd.DataFrame()
    for key, group in shared.groupby(groups):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(groups, key)), **metrics(group)})
    return pd.DataFrame(rows)


def benchmark(
    data: pd.DataFrame,
    names: list[str],
    folds: int = 4,
    step: int = 13,
    output: Path | None = None,
    sliding_weeks: int | None = None,
    min_train_weeks: int = 52,
) -> tuple:
    """Porównaj na wspólnych celach; niepowodzenia pozostają w surowym raporcie."""
    output = Path(output or OUTPUT / "v2")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    configuration = {
        "models": names,
        "folds": folds,
        "step": step,
        "sliding_weeks": sliding_weeks,
        "min_train_weeks": min_train_weeks,
        "parameters": {n: create_model(n).configuration() for n in names},
    }
    metadata = experiment_metadata(data, configuration)

    def checkpoint(predictions, diagnostics, losses):
        for name, frame in (
            ("checkpoint_predictions.csv", predictions),
            ("checkpoint_diagnostics.csv", diagnostics),
        ):
            atomic_write(output / name, frame.to_csv(index=False).encode("utf-8"))

    predictions, diagnostics, losses = run_validation(
        data, names, folds, step, min_train_weeks, sliding_weeks, checkpoint=checkpoint
    )
    shared, active = common_observations(predictions)
    summary = summarize(shared, ["model", "disease"])
    availability = predictions.assign(
        success=np.isfinite(predictions.prediction),
        target_available=np.isfinite(predictions.target),
    )
    availability = (
        availability.groupby(["model", "disease"])
        .agg(
            prediction_rows=("prediction", "size"),
            successful_predictions=("success", "sum"),
            observed_targets=("target_available", "sum"),
            runtime_seconds=("runtime_seconds", "sum"),
        )
        .reset_index()
    )
    # runtime jest powtarzany po wierszach: raportujemy jedną wartość na fold/model.
    runtime = (
        predictions.groupby(["fold", "model"])
        .runtime_seconds.first()
        .groupby("model")
        .sum()
    )
    availability["runtime_seconds"] = availability.model.map(runtime)
    availability["expected_predictions"] = folds * len(REGIONS) * 8
    availability["missing_inputs"] = (
        availability.expected_predictions - availability.prediction_rows
    )
    availability["success_rate"] = (
        availability.successful_predictions / availability.expected_predictions
    )
    summary = availability.merge(summary, on=["model", "disease"], how="left")
    reports = {
        "benchmark.csv": summary,
        "benchmark_predictions.csv": predictions,
        "benchmark_horizons.csv": summarize(shared, ["model", "disease", "horizon"]),
        "benchmark_regions.csv": summarize(shared, ["model", "disease", "region"]),
        "benchmark_windows.csv": summarize(
            shared, ["model", "disease", "fold", "season"]
        ),
        "overfitting_report.csv": losses,
        "calibration_report.csv": summarize(shared, ["model", "disease", "horizon"]),
        "peak_errors.csv": peak_metrics(shared),
        "model_diagnostics.csv": diagnostics,
    }
    for name, frame in reports.items():
        atomic_write(output / name, frame.to_csv(index=False).encode("utf-8"))
    if "persistence" in active and not shared.empty:
        selection = choose_models(predictions)
        selection["data_sha256"] = experiment_metadata(data, {})["data_sha256"]
        write_json(output / "model_selection.json", selection)
    else:
        write_json(
            output / "model_selection.json",
            {
                "schema_version": 2,
                "choices": [],
                "reason": "No common observations or persistence baseline unavailable.",
            },
        )
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["source_changed_during_run"] = (
        metadata["source_sha256"] != experiment_metadata(data, {})["source_sha256"]
    )
    metadata["elapsed_seconds"] = time.perf_counter() - started
    metadata["common_rows_per_model"] = len(shared) // len(active) if active else 0
    write_json(output / "experiment_metadata.json", metadata)
    try:
        plot_benchmark(predictions, shared, summary, losses, output)
    except ImportError:
        print("Brak matplotlib: pominięto wykresy, raporty CSV zapisane.")
    print(summary.round(4).to_string(index=False), flush=True)
    print(
        f"Ocena rozwojowa; wspólne obserwacje/model: {metadata['common_rows_per_model']}.",
        flush=True,
    )
    return summary, predictions


def plot_benchmark(predictions, shared, summary, losses, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, disease in zip(axes, DISEASES):
        group = summary[summary.disease == disease].dropna(subset=["MAE"])
        ax.bar(group.model, group.MAE)
        ax.set_title(disease)
        ax.set_ylabel("MAE /100k")
        ax.tick_params(axis="x", rotation=70)
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, disease in zip(axes, DISEASES):
        for model, group in shared[shared.disease == disease].groupby("model"):
            values = (
                group.assign(error=(group.prediction - group.target).abs())
                .groupby("horizon")
                .error.mean()
            )
            ax.plot(values.index, values, label=model)
        ax.set_title(disease)
        ax.set_xlabel("Horyzont tygodniowy")
        ax.set_ylabel("MAE /100k")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "horizon_errors.png", dpi=140)
    plt.close(fig)
    if not losses.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        for (model, disease), group in losses.groupby(["model", "disease"]):
            ax.plot(
                group.training_rows,
                group.generalization_gap,
                marker="o",
                label=f"{model} {disease}",
            )
        ax.set_xlabel("Liczba wierszy treningowych (skorelowane okna)")
        ax.set_ylabel("Validation MAE - train MAE")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(output / "generalization_gap.png", dpi=140)
        plt.close(fig)
    peaks = peak_metrics(shared)
    if not peaks.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        for model, group in peaks.groupby("model"):
            ax.scatter(
                group.peak_timing_error_weeks,
                group.peak_magnitude_error,
                s=12,
                alpha=0.35,
                label=model,
            )
        ax.set_xlabel("Błąd maksimum okna: tygodnie")
        ax.set_ylabel("Błąd wysokości /100k")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(output / "peak_errors.png", dpi=140)
        plt.close(fig)
    if not shared.empty:
        selected = shared[(shared.model == "hgb") & (shared.region == "ŁÓDZKIE")]
        if selected.empty:
            selected = shared[shared.model == shared.model.iloc[0]]
            selected = selected[selected.region == selected.region.iloc[0]]
        fig, axes = plt.subplots(3, 1, figsize=(10, 9))
        for ax, disease in zip(axes, DISEASES):
            values = selected[
                (selected.disease == disease) & (selected.fold == selected.fold.max())
            ].sort_values("target_date")
            ax.plot(values.target_date, values.target, label="Obserwacje")
            ax.plot(values.target_date, values.prediction, "--", label="Prognoza")
            ax.fill_between(
                values.target_date,
                values.lower90,
                values.upper90,
                alpha=0.2,
                label="Empiryczny przedział 90%",
            )
            ax.set_title(disease)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / "predictions_intervals.png", dpi=140)
        plt.close(fig)


def forecast_v2(
    data: pd.DataFrame,
    model_name: str = "auto",
    disease: str | None = None,
    output: Path | None = None,
    selection_path: Path | None = None,
    region: str | None = None,
    persist: bool = True,
) -> pd.DataFrame:
    require_complete_panel(data)
    if region and region.upper() not in REGIONS:
        raise ValueError(f"Nieznane województwo: {region}")
    output = Path(output or OUTPUT / "v2")
    origin = data.date.max()
    selected_data = data[data.disease == disease].copy() if disease else data
    if selected_data.empty or disease is not None and disease not in DISEASES:
        raise ValueError("Nieznana choroba.")
    samples = build_samples(selected_data)
    future = build_samples(selected_data, include_future=True)
    future = future[future.origin == origin].copy()
    expected = (1 if disease else 3) * len(REGIONS) * 8
    if len(future) != expected:
        raise ValueError(
            f"Niekompletne wejścia: oczekiwano {expected}, uzyskano {len(future)}."
        )
    if model_name == "auto":
        path = Path(selection_path or output / "model_selection.json")
        selection = json.loads(path.read_text(encoding="utf-8"))
        if selection.get("schema_version") != 2 or not selection.get("choices"):
            raise ValueError("Najpierw uruchom benchmark v2 z persistence.")
        if pd.Timestamp(selection["last_target_date"]) > origin:
            raise ValueError(
                "Selekcja modeli korzysta z etykiet późniejszych niż prognoza."
            )
        choices = {
            (row["disease"], row["horizon"]): row["model"]
            for row in selection["choices"]
        }
        future["model"] = [
            choices.get((d, h)) for d, h in zip(future.disease, future.horizon)
        ]
        if future.model.isna().any():
            raise ValueError("Brak wyboru modelu dla części chorób/horyzontów.")
    else:
        future["model"] = model_name
    future["prediction"] = np.nan
    diagnostics = []
    for name, indices in future.groupby("model").groups.items():
        model = create_model(name).fit(samples, selected_data)
        future.loc[indices, "prediction"] = model.predict(future.loc[indices])
        diagnostics.extend(
            {"model": name, **row} for row in getattr(model, "diagnostics", [])
        )
    if not np.isfinite(future.prediction).all():
        write_json(output / "forecast_failures.json", diagnostics)
        raise ValueError(
            "Niepełna prognoza: szczegóły w forecast_failures.json; brak cichej prognozy awaryjnej."
        )
    # Kalibracja na dawnych predykcjach benchmarku, wyłącznie etykiety wcześniejsze niż origin.
    historical_path = output / "current_calibration_predictions.csv"
    if not historical_path.exists():
        historical_path = output / "benchmark_predictions.csv"
    past = (
        pd.read_csv(historical_path, parse_dates=["origin", "target_date"])
        if historical_path.exists()
        else pd.DataFrame()
    )
    if not past.empty:
        known = selected_data.rename(
            columns={"date": "target_date", "incidence": "current_target"}
        )
        calibration = past.merge(
            known[["disease", "region", "target_date", "current_target"]],
            on=["disease", "region", "target_date"],
            how="inner",
        )
        # Błędów z innego lub zrewidowanego zbioru nie wykorzystujemy bez ostrzeżenia.
        match = np.isclose(
            calibration.target, calibration.current_target, equal_nan=False
        )
        removed = int((~match & calibration.target.notna()).sum())
        if removed:
            print(
                f"Pominięto {removed} zrewidowanych lub niezgodnych celów kalibracji."
            )
        past = calibration.loc[match].drop(columns="current_target")
    result = add_intervals(future, past)
    columns = [
        "disease",
        "region",
        "origin",
        "target_date",
        "horizon",
        "model",
        "prediction",
        "lower90",
        "upper90",
        "calibration_n",
    ]
    result = result[columns]
    result["unit"] = "reported_cases_per_100k"
    if not persist:
        return result
    atomic_write(output / "forecast.csv", result.to_csv(index=False).encode("utf-8"))
    peaks = result.loc[result.groupby(["disease", "region"]).prediction.idxmax()]
    atomic_write(output / "peaks.csv", peaks.to_csv(index=False).encode("utf-8"))
    write_json(
        output / "forecast_metadata.json",
        experiment_metadata(selected_data, {"model": model_name}),
    )
    # Niezmienny zapis prospektywny: ta sama konfiguracja i wejścia dają tę samą nazwę, bez nadpisywania.
    digest = hashlib.sha256(result.to_csv(index=False).encode()).hexdigest()
    snapshot = output / "prospective" / f"{origin.date()}_{digest[:12]}.csv"
    if not snapshot.exists():
        atomic_write(snapshot, result.to_csv(index=False).encode("utf-8"))
        write_json(
            snapshot.with_suffix(".json"),
            experiment_metadata(
                selected_data, {"model": model_name, "forecast_sha256": digest}
            ),
        )
    displayed = (
        result[result.region == region.upper()]
        if region
        else result[result.horizon == 1]
    )
    print(displayed.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(
        f"Zapisano {len(result)} prognozy; brak przedziału oznacza niewystarczającą kalibrację OOS."
    )
    return result


def evaluate_prospective(
    data: pd.DataFrame, output: Path | None = None
) -> pd.DataFrame:
    """Ocenia tylko cele rozpoczynające się po rzeczywistej dacie zapisania prognozy."""
    output = Path(output or OUTPUT / "v2")
    rows = []
    for path in sorted((output / "prospective").glob("*.csv")):
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        expected = metadata["configuration"]["forecast_sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Naruszona integralność prognozy {path.name}.")
        issued = (
            pd.Timestamp(metadata["created_utc"])
            .tz_convert("UTC")
            .tz_localize(None)
            .normalize()
        )
        forecast = pd.read_csv(path, parse_dates=["origin", "target_date"])
        forecast = forecast[forecast.target_date > issued]
        if forecast.empty:
            continue
        actual = data.rename(columns={"date": "target_date", "incidence": "target"})
        merged = forecast.merge(
            actual[["disease", "region", "target_date", "target"]],
            on=["disease", "region", "target_date"],
            how="inner",
            validate="many_to_one",
        )
        merged["issued_utc"] = metadata["created_utc"]
        merged["forecast_file"] = path.name
        rows.append(merged)
    if not rows or all(row.empty for row in rows):
        result = pd.DataFrame(
            columns=["model", "disease", "horizon", "samples", "MAE", "RMSE", "bias"]
        )
        atomic_write(
            output / "prospective_predictions.csv",
            b"model,disease,region,target_date,target,prediction\n",
        )
        print("Brak nowych obserwacji kwalifikujących się do oceny prospektywnej.")
    else:
        details = pd.concat(rows, ignore_index=True)
        result = summarize(details, ["model", "disease", "horizon"])
        atomic_write(
            output / "prospective_predictions.csv",
            details.to_csv(index=False).encode("utf-8"),
        )
        print(result.round(4).to_string(index=False))
    atomic_write(
        output / "prospective_metrics.csv", result.to_csv(index=False).encode("utf-8")
    )
    return result


def combine_dashboard_auto(
    result: pd.DataFrame, selection: dict, origin: pd.Timestamp
) -> pd.DataFrame:
    """Auto wybiera choroba/horyzont z tego samego przebiegu prognozowania."""
    if selection.get("schema_version") != 2 or not selection.get("choices"):
        raise ValueError("Niepoprawna konfiguracja selekcji Auto.")
    if pd.Timestamp(selection["last_target_date"]) > origin:
        raise ValueError("Selekcja Auto korzysta z przyszłych etykiet.")
    choices = pd.DataFrame(selection["choices"])[["disease", "horizon", "model"]]
    if choices.duplicated(["disease", "horizon"]).any():
        raise ValueError("Powtórzone wybory Auto.")
    auto = result.merge(
        choices, on=["disease", "horizon", "model"], validate="many_to_one"
    )
    expected = result[["disease", "region", "horizon"]].drop_duplicates()
    if len(auto) != len(expected):
        raise ValueError("Brak modelu wybranego przez Auto dla części prognoz.")
    auto = auto.copy()
    auto["selected_model"] = auto["model"]
    auto["model"] = "auto"
    return auto


def forecast_dashboard_models(data: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Przelicza warianty i Auto na jednym snapshotcie; zamraża prognozy do późniejszej oceny."""
    output = Path(output)
    names = ("persistence", "seasonal", "ridge", "hgb", "lightgbm")
    forecasts = []
    for name in names:
        print(f"Prognoza przyszłych tygodni: {name}", flush=True)
        forecasts.append(forecast_v2(data, name, output=output, persist=False))
    result = pd.concat(forecasts, ignore_index=True)
    selection_path = output / "model_selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selection_source = "saved_validation_selection"
    else:
        selection = {
            "schema_version": 2,
            "last_target_date": str(data.date.max().date()),
            "choices": [
                dict(disease=d, horizon=h, model="persistence")
                for d in DISEASES
                for h in range(1, 9)
            ],
        }
        selection_source = "persistence_until_validated_selection"
    auto = combine_dashboard_auto(result, selection, data.date.max())
    combined = pd.concat([result, auto], ignore_index=True)
    metadata = experiment_metadata(
        data,
        {
            "models": [*names, "auto"],
            "selection_source": selection_source,
            "auto_choices": selection["choices"],
        },
    )
    digest = hashlib.sha256(combined.to_csv(index=False).encode()).hexdigest()
    snapshot = (
        output / "prospective" / f"{data.date.max().date()}_models_{digest[:12]}.csv"
    )
    if not snapshot.exists():
        atomic_write(snapshot, combined.to_csv(index=False).encode("utf-8"))
        frozen_metadata = {
            **metadata,
            "configuration": {**metadata["configuration"], "forecast_sha256": digest},
        }
        write_json(snapshot.with_suffix(".json"), frozen_metadata)
    atomic_write(
        output / "model_forecasts.csv", result.to_csv(index=False).encode("utf-8")
    )
    atomic_write(output / "forecast.csv", auto.to_csv(index=False).encode("utf-8"))
    write_json(output / "forecast_metadata.json", metadata)
    return result
