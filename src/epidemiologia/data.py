"""Pobieranie, sprawdzanie i wersjonowanie danych Centrum e-Zdrowia."""

from datetime import date, datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import os
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


SOURCE = "https://ezdrowie.gov.pl/pobierz/14553"
SOURCE_PAGE = (
    "https://ezdrowie.gov.pl/portal/home/badania-i-dane/raport-o-chorobach-zakaznych"
)
DISEASES = ("Grypa", "COVID-19", "RSV")

REGIONS = (
    "DOLNOŚLĄSKIE",
    "KUJAWSKO-POMORSKIE",
    "LUBELSKIE",
    "LUBUSKIE",
    "ŁÓDZKIE",
    "MAŁOPOLSKIE",
    "MAZOWIECKIE",
    "OPOLSKIE",
    "PODKARPACKIE",
    "PODLASKIE",
    "POMORSKIE",
    "ŚLĄSKIE",
    "ŚWIĘTOKRZYSKIE",
    "WARMIŃSKO-MAZURSKIE",
    "WIELKOPOLSKIE",
    "ZACHODNIOPOMORSKIE",
)


def require_complete_panel(data: pd.DataFrame) -> None:
    """Nie pozwala uznać niepełnego wejścia za kompletne 48 szeregów."""
    expected = {(d, r) for d in DISEASES for r in REGIONS}
    actual = set(data[["disease", "region"]].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(
            f"Niepełny panel. Brak: {sorted(expected - actual)}; nadmiar: {sorted(actual - expected)}"
        )


_SOURCE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(
    os.environ.get(
        "EPIDEMIOLOGY_HOME",
        str(_SOURCE_ROOT if (_SOURCE_ROOT / "pyproject.toml").exists() else Path.cwd()),
    )
).resolve()
DATA = ROOT / "data"
OUTPUT = ROOT / "reports"
PROCESSED_FILE = DATA / "processed" / "weekly.csv"


def atomic_write(path: Path, content: bytes) -> None:
    """Zastępuje plik po zakończeniu zapisu do pliku tymczasowego."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Sprawdza tabelę wojewódzką i nadaje wspólny format kolumn."""
    columns = {
        "Choroba": "disease",
        "Rok": "year",
        "Numer tygodnia": "week",
        "Województwo": "region",
        "Liczba przypadków na 100k": "incidence",
    }
    missing_columns = set(columns) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Brak kolumn e-Zdrowie: {sorted(missing_columns)}")

    data = frame.rename(columns=columns)[list(columns.values())].copy()
    data = data[data["disease"].isin(DISEASES)].copy()

    if set(data["disease"]) != set(DISEASES):
        raise ValueError("Źródło nie zawiera wszystkich trzech chorób.")
    if data["region"].isna().any():
        raise ValueError("Brak województwa.")

    data["region"] = data["region"].astype(str).str.strip().str.upper()
    for column in ["year", "week", "incidence"]:
        data[column] = pd.to_numeric(data[column], errors="raise")

    if data[["year", "week", "incidence"]].isna().any().any():
        raise ValueError("Brak wartości w źródle.")
    if (data["incidence"] < 0).any() or not np.isfinite(data["incidence"]).all():
        raise ValueError("Niepoprawna zachorowalność.")
    if ((data["year"] % 1 != 0) | (data["week"] % 1 != 0)).any():
        raise ValueError("Rok i tydzień muszą być całkowite.")

    dates = [
        date.fromisocalendar(int(year), int(week), 1)
        for year, week in zip(data["year"], data["week"])
    ]
    data["date"] = pd.to_datetime(dates)

    keys = ["disease", "region", "date"]
    if data.duplicated(keys).any():
        raise ValueError("Duplikaty choroba/województwo/tydzień.")

    data["unit"] = "reported_cases_per_100k"
    return data.sort_values(keys).reset_index(drop=True)


def ingest(content: bytes, source: str = SOURCE) -> dict:
    """Zapisuje surowy arkusz, dane przetworzone i metadane źródła."""
    digest = hashlib.sha256(content).hexdigest()
    original = pd.read_excel(io.BytesIO(content), sheet_name="Tabela 3", skiprows=5)
    data = normalize(original)
    retrieved_at = datetime.now(timezone.utc)

    if data["date"].max() > pd.Timestamp(retrieved_at.date()):
        raise ValueError("Źródło zawiera tygodnie z przyszłości.")

    filename = f"ezdrowie_{retrieved_at:%Y%m%dT%H%M%S}_{digest[:12]}.xlsx"
    snapshot = DATA / "raw" / filename
    atomic_write(snapshot, content)
    atomic_write(PROCESSED_FILE, data.to_csv(index=False).encode("utf-8"))

    gaps = {}
    for (disease, region), observations in data.groupby(["disease", "region"]):
        expected_weeks = pd.date_range(
            observations["date"].min(),
            observations["date"].max(),
            freq="W-MON",
        )
        missing_count = len(
            expected_weeks.difference(pd.DatetimeIndex(observations["date"]))
        )
        if missing_count:
            gaps[f"{disease}/{region}"] = missing_count

    public_source = source
    if not source.startswith(("https://", "http://")):
        public_source = Path(source).name

    metadata = {
        "source": public_source,
        "source_page": SOURCE_PAGE,
        "retrieved_at_utc": retrieved_at.isoformat(),
        "sha256": digest,
        "snapshot": snapshot.relative_to(ROOT).as_posix(),
        "rows": len(data),
        "regions": sorted(data["region"].unique().tolist()),
        "diseases": list(DISEASES),
        "first_week": str(data["date"].min().date()),
        "last_week": str(data["date"].max().date()),
        "missing_weeks": gaps,
        "unit": "reported_cases_per_100k",
        "historical_revision_warning": (
            "Historia pochodzi z obecnej wersji źródła. "
            "Nie znamy opóźnień zgłoszeń w dawnych dniach publikacji."
        ),
    }
    serialized = json.dumps(metadata, indent=2, ensure_ascii=False).encode("utf-8")
    atomic_write(DATA / "manifest.json", serialized)
    return metadata


def download() -> dict:
    """Pobiera oficjalny arkusz i ponawia próbę przy błędach połączenia."""
    for attempt in range(3):
        try:
            request = Request(
                SOURCE, headers={"User-Agent": "EpidemiologiaResearch/0.1"}
            )
            with urlopen(request, timeout=60) as response:
                return ingest(response.read())
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def load() -> pd.DataFrame:
    data = pd.read_csv(PROCESSED_FILE, parse_dates=["date"])
    if set(data["disease"]) != set(DISEASES):
        raise ValueError("Niekompletny zbiór chorób. Uruchom download.")
    if data.duplicated(["disease", "region", "date"]).any():
        raise ValueError("Duplikaty choroba/region/tydzień w danych przetworzonych.")
    if not set(data.region).issubset(REGIONS):
        raise ValueError("Nieznane województwo w danych.")
    data["incidence"] = pd.to_numeric(data.incidence, errors="raise")
    if not np.isfinite(data.incidence).all() or (data.incidence < 0).any():
        raise ValueError("Niepoprawna zapadalność w danych.")
    if data.date.isna().any() or not data.date.dt.dayofweek.eq(0).all():
        raise ValueError("Daty tygodni muszą oznaczać poniedziałek ISO.")
    if not data["unit"].eq("reported_cases_per_100k").all():
        raise ValueError("Niepoprawne jednostki zapadalności.")
    return data.sort_values(["disease", "region", "date"]).reset_index(drop=True)
