"""Komendy pobierania danych, prognozowania i testów historycznych."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from .data import download, ingest
from .pipeline import backtest, forecast, prepare_data
from .models import MODEL_NAMES


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wspólny model grypy, COVID-19 i RSV.")
    commands = parser.add_subparsers(dest="command")

    commands.add_parser("download", help="Pobierz aktualne dane e-Zdrowie.")

    ingestion = commands.add_parser("ingest", help="Wczytaj pobrany arkusz XLSX.")
    ingestion.add_argument("xlsx", type=Path, help="Ścieżka do arkusza e-Zdrowie.")

    commands.add_parser("backtest", help="Oceń model na danych z 2026 roku.")

    prediction = commands.add_parser(
        "forecast", aliases=["run"], help="Wytrenuj model i wygeneruj prognozy."
    )
    prediction.add_argument("--as-of", help="Ostatnia data obserwacji, np. 2026-10-26.")
    prediction.add_argument("--region", help="Województwo wyświetlane w terminalu.")

    prediction.add_argument(
        "--model",
        choices=["auto", *MODEL_NAMES],
        help="Jawny wybór uruchamia pipeline v2.",
    )
    prediction.add_argument("--disease", choices=["Grypa", "COVID-19", "RSV"])
    prediction.add_argument("--output", type=Path, help="Katalog raportów v2.")

    comparison = commands.add_parser("benchmark", help="Krocząca walidacja modeli v2.")
    comparison.add_argument(
        "--models",
        default="persistence,seasonal,ridge,hgb",
        help="Nazwy rozdzielone przecinkiem lub all.",
    )
    comparison.add_argument("--folds", type=int, default=4)
    comparison.add_argument("--step", type=int, default=13)
    comparison.add_argument("--sliding-weeks", type=int)
    comparison.add_argument("--output", type=Path)
    comparison.add_argument("--as-of")

    diagnosis = commands.add_parser(
        "diagnose", help="Krzywe uczenia, ablation i złożoność."
    )
    diagnosis.add_argument("--overfitting", action="store_true")
    diagnosis.add_argument("--folds", type=int, default=3)
    diagnosis.add_argument("--output", type=Path)

    analysis = commands.add_parser(
        "sensitivity", help="Wrażliwość modelu mechanistycznego."
    )
    analysis.add_argument(
        "--model", choices=["sir", "seir", "sirs", "seirs"], default="seirs"
    )
    analysis.add_argument(
        "--disease", choices=["Grypa", "COVID-19", "RSV"], default="Grypa"
    )
    analysis.add_argument("--region", default="ŁÓDZKIE")
    analysis.add_argument("--output", type=Path)
    prospective = commands.add_parser(
        "evaluate-prospective", help="Oceń zamrożone prognozy na nowych obserwacjach."
    )
    prospective.add_argument("--output", type=Path)
    research = commands.add_parser(
        "study", help="Gęsty benchmark i sekwencyjna ocena auto oraz przedziałów."
    )
    research.add_argument("--folds", type=int, default=23)
    research.add_argument("--step", type=int, default=4)
    research.add_argument(
        "--snapshot", type=Path, help="Zamrożony CSV do odtworzenia eksperymentu."
    )
    research.add_argument("--output", type=Path)
    calibration = commands.add_parser(
        "calibrate", help="Przelicz kalibrację OOS po aktualizacji źródła."
    )
    calibration.add_argument("--output", type=Path)
    board = commands.add_parser(
        "dashboard", help="Zbuduj lokalny interaktywny raport HTML."
    )
    board.add_argument("--output", type=Path)
    board.add_argument(
        "--refresh-data",
        action="store_true",
        help="Pobierz dane przed wspólną aktualizacją modeli i Auto.",
    )
    frozen = commands.add_parser("freeze", help="Zamroź protokół i migawkę danych.")
    frozen.add_argument("--output", type=Path)
    refresh = commands.add_parser(
        "refresh", help="Pobierz nowe obserwacje i oceń zapisane prognozy."
    )
    refresh.add_argument("--output", type=Path)
    return parser


def main() -> None:
    parser = create_parser()
    arguments = parser.parse_args()

    try:
        if arguments.command == "download":
            metadata = download()
            print(json.dumps(metadata, ensure_ascii=False, indent=2))
        elif arguments.command == "ingest":
            content = arguments.xlsx.read_bytes()
            metadata = ingest(content, source=arguments.xlsx.name)
            print(json.dumps(metadata, ensure_ascii=False, indent=2))
        elif arguments.command == "backtest":
            backtest()
        elif arguments.command == "study":
            from .study import study

            if arguments.snapshot:
                import pandas as pd
                from .data import require_complete_panel

                research_data = pd.read_csv(arguments.snapshot, parse_dates=["date"])
                require_complete_panel(research_data)
            else:
                research_data = prepare_data()
            study(research_data, arguments.folds, arguments.step, arguments.output)
        elif arguments.command == "calibrate":
            from .study import calibrate

            calibrate(prepare_data(), arguments.output)
        elif arguments.command == "freeze":
            from .study import freeze

            freeze(prepare_data(), arguments.output)
        elif arguments.command == "dashboard":
            from .dashboard import dashboard

            from .experiments import forecast_dashboard_models
            from .data import OUTPUT

            if arguments.refresh_data:
                download()
            data = prepare_data()
            output = arguments.output or OUTPUT / "study"
            from .experiments import evaluate_prospective

            evaluate_prospective(data, output)
            forecast_dashboard_models(data, output)
            dashboard(data, output)
        elif arguments.command == "refresh":
            from .experiments import evaluate_prospective, forecast_dashboard_models
            from .dashboard import dashboard
            from .data import OUTPUT

            download()
            data = prepare_data()
            output = arguments.output or OUTPUT / "study"
            evaluate_prospective(data, output)
            forecast_dashboard_models(data, output)
            dashboard(data, output)
        elif arguments.command == "benchmark":
            from .experiments import benchmark

            names = (
                list(MODEL_NAMES)
                if arguments.models == "all"
                else list(dict.fromkeys(arguments.models.split(",")))
            )
            if set(names) - set(MODEL_NAMES):
                raise ValueError(
                    f"Nieznane modele: {sorted(set(names) - set(MODEL_NAMES))}"
                )
            benchmark(
                prepare_data(arguments.as_of),
                names,
                arguments.folds,
                arguments.step,
                arguments.output,
                arguments.sliding_weeks,
            )
        elif arguments.command == "evaluate-prospective":
            from .experiments import evaluate_prospective

            evaluate_prospective(prepare_data(), arguments.output)
        elif arguments.command == "diagnose":
            from .validation.overfitting import diagnose

            diagnose(prepare_data(), arguments.output, arguments.folds)
        elif arguments.command == "sensitivity":
            from .sensitivity import sensitivity

            sensitivity(
                prepare_data(),
                arguments.model,
                arguments.disease,
                arguments.region.upper(),
                arguments.output,
            )
        elif (
            getattr(arguments, "model", None)
            or getattr(arguments, "disease", None)
            or getattr(arguments, "output", None)
        ):
            from .experiments import forecast_v2

            forecast_v2(
                prepare_data(arguments.as_of),
                arguments.model or "hgb",
                arguments.disease,
                arguments.output,
                region=arguments.region,
            )
        else:
            forecast(
                as_of=getattr(arguments, "as_of", None),
                region=getattr(arguments, "region", None),
            )
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"Błąd: {error}\n")


if __name__ == "__main__":
    main()
