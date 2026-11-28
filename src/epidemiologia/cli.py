"""Komendy pobierania danych, prognozowania i testów historycznych."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from .data import download, ingest
from .pipeline import backtest, forecast


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wspólny model grypy, COVID-19 i RSV.")
    commands = parser.add_subparsers(dest="command")

    commands.add_parser("download", help="Pobierz aktualne dane e-Zdrowie.")

    ingestion = commands.add_parser("ingest", help="Wczytaj pobrany arkusz XLSX.")
    ingestion.add_argument("xlsx", type=Path, help="Ścieżka do arkusza e-Zdrowie.")

    commands.add_parser("backtest", help="Oceń model na danych z 2026 roku.")

    prediction = commands.add_parser("forecast", aliases=["run"], help="Wytrenuj model i wygeneruj prognozy.")
    prediction.add_argument("--as-of", help="Ostatnia data obserwacji, np. 2026-10-26.")
    prediction.add_argument("--region", help="Województwo wyświetlane w terminalu.")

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
        else:
            forecast(
                as_of=getattr(arguments, "as_of", None),
                region=getattr(arguments, "region", None),
            )
    except (ValueError, OSError) as error:
        parser.exit(1, f"Błąd: {error}\n")


if __name__ == "__main__":
    main()
