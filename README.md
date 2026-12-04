# Regional Epidemiological Forecasting Framework

Prognozowanie zgłoszonej tygodniowej zapadalności na grypę, COVID-19 i RSV dla 16 województw, na 1–8 tygodni. Wersja 2 dodaje wspólny interfejs modeli, równania epidemiologiczne i walidację kroczącą. Dotychczasowy HGB i polecenia pierwszej wersji pozostają dostępne. Rozwój v2 odbywa się na `feature/epidemiology-v2`.

## Instalacja

Python **3.12–3.14**. Zestaw wersji w `requirements.lock` pochodzi ze środowiska lokalnego; zgodność pozostałych wersji i systemów jest sprawdzana przez macierz CI.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.lock
python -m pip install --no-deps .
python -m pip check
```

Na Linux/macOS aktywacja: `source .venv/bin/activate`. LightGBM i coverage znajdują się w locku. Lżejsza instalacja bez tych dodatków: `python -m pip install .`; dodatki osobno: `python -m pip install ".[boost,test]"`.

## Uruchomienie

```powershell
python main.py download
python main.py benchmark --models persistence,seasonal,ridge,hgb
python main.py benchmark --models all
python main.py benchmark --models sir,sirs,seirs
python main.py diagnose --overfitting
python main.py sensitivity --model seirs --disease RSV
python main.py forecast --model seirs --disease RSV
python main.py forecast --model auto
python main.py evaluate-prospective
```

Benchmark domyślnie używa 4 okien co 13 tygodni. Można zmienić `--folds`, `--step`, `--sliding-weeks`, `--as-of` i `--output`. `all` obejmuje także kosztowną zagnieżdżoną walidację hybryd. Podstawowe testy CI nie pobierają danych i nie wykonują pełnego benchmarku. Osobny workflow benchmarku uruchamia się ręcznie.

Dostępne modele: `persistence`, `seasonal`, `ridge`, `sarima`, `hgb`, `lightgbm`, `sir`, `seir`, `sirs`, `seirs`, `hybrid_ridge`, `hybrid_hgb`. `auto` wybiera model dla choroby i horyzontu z wcześniejszego benchmarku obejmującego persistence. Odrzuca wybór korzystający z przyszłych celów.

Stare polecenia nadal działają:

```powershell
python main.py
python main.py forecast --region MAZOWIECKIE
python main.py forecast --as-of 2026-10-26
python main.py backtest
python main.py ingest dane.xlsx
```

Bez `--model` używany jest zachowany pipeline HGB v1. Parametr `--disease` uruchamia v2. Po instalacji można używać także `epidemiologia` lub `python -m epidemiologia`.

## Architektura

```text
src/epidemiologia/
  data.py                pobieranie, jednostki, walidacja i manifest
  features.py            cechy wyłącznie z dostępnej historii
  models/                baseline, Ridge/SARIMA, ML, SIR/SEIR/SIRS/SEIRS, hybryda
  configs/               scenariusze biologiczne YAML
  validation/            walk-forward, metryki, kalibracja, selekcja, diagnostyka
  experiments.py         benchmark i prognozy v2
  sensitivity.py         wrażliwość założeń i przebieg S/E/I/R
  pipeline.py            zachowany pipeline v1
  cli.py                 polecenia
```

Uruchomienie ze źródeł zapisuje dane w projekcie. Instalowany pakiet używa bieżącego katalogu; `EPIDEMIOLOGY_HOME` pozwala jawnie wskazać katalog danych i raportów.

`tests/` zawiera testy jednostkowe oraz pełny syntetyczny panel 3×16×8. Dane rzeczywiste są pobierane z [Centrum e-Zdrowia](https://ezdrowie.gov.pl/portal/home/badania-i-dane/raport-o-chorobach-zakaznych) i pomijane przez Git. Niepowodzenie pobrania nie blokuje testów offline.

## Raporty

V2 zapisuje wyniki w `reports/v2/`: `benchmark.csv`, `benchmark_predictions.csv`, `benchmark_horizons.csv`, `benchmark_regions.csv`, `benchmark_windows.csv`, `overfitting_report.csv`, `calibration_report.csv`, `peak_errors.csv`, `model_diagnostics.csv`, `model_selection.json` i `experiment_metadata.json`.

`evaluate-prospective` sprawdza hash zapisanych prognoz i ocenia wyłącznie tygodnie rozpoczynające się po faktycznej dacie ich zapisania, gdy pojawią się nowe obserwacje.

Prognoza: `forecast.csv`, `peaks.csv`, `forecast_metadata.json` oraz kopia z hashem w `prospective/`. Analiza wrażliwości: `sensitivity_analysis.csv`, `compartments.csv`. Generowane wykresy pokazują porównania modeli, błędy według horyzontu, prognozy z przedziałami, błędy maksimum okna, krzywe uczenia i dynamikę przedziałów. Starsze raporty CSV i lokalny raport XLSX pozostają w `reports/`; XLSX nie jest automatycznie aktualizowany przez v2.

Brak przedziału oznacza niewystarczającą liczbę wcześniejszych błędów OOS. Nieudana kalibracja modelu mechanistycznego jest raportowana, bez ukrytej zamiany na inną prognozę. Oczekiwana pełna prognoza zawiera **384 wiersze**.

## Interpretacja wyników

Dane 2026 były używane do wcześniejszego wyboru modeli, dlatego aktualne porównania są **oceną rozwojową**, nie niezależnym testem końcowym. Początkowe wyniki HGB v1: MAE Grypa 18,37, COVID-19 3,82, RSV 1,99; dotyczą innej procedury niż benchmark v2 i nie należy ich bezpośrednio porównywać.

Modele przedziałowe operują na frakcjach populacji, a obserwację stanowi tygodniowy napływ nowych zakażeń pomnożony przez wykrywalność. Parametry odporności i wykrywalności są scenariuszami; nie można ich zidentyfikować z samych zgłoszeń. Przedziały empiryczne nie mają gwarancji pokrycia przy zmianach raportowania i zależności czasowej. Szczyt oznacza maksimum ośmiotygodniowego okna.

[Metodologia, literatura i ograniczenia](docs/methodology-v2.md) · [Plan zmian](docs/implementation-v2.md) · [Przebieg wdrożenia i wyniki](docs/progress-v2.md)

## Testy

```powershell
python -m unittest discover -s tests -v
python -m coverage run --source=src/epidemiologia -m unittest discover -s tests -v
python -m coverage report
```

GitHub Actions sprawdza instalację, CLI, `pip check` i testy na Pythonie 3.12/3.13/3.14, Windows i Linux. Raport coverage jest artefaktem workflow. Uruchomienie macierzy zdalnej wymaga wypchnięcia brancha. Dashboard pozostaje kolejnym etapem po ocenie jakości modeli.

## Rozszerzona ocena i dashboard

```powershell
python main.py study --folds 23 --step 4
python main.py calibrate --output reports/study
python main.py forecast --model auto --output reports/study
python main.py dashboard
python main.py freeze
python main.py refresh --output reports/study
```

`study` obejmuje 23 daty od stycznia 2025 do września 2026 dla pierwotnego snapshotu. `--snapshot plik.csv` pozwala odtworzyć eksperyment na zapisanej migawce. Późniejsze snapshoty przesuwają daty okien. Wiersze i okna są skorelowane; 23 daty nie oznaczają 23 niezależnych sezonów.

Główna analiza sekwencyjna porównuje pięciu stałych kandydatów: persistence, seasonal, Ridge, HGB i LightGBM. SARIMA pozostaje dodatkowym benchmarkiem, ponieważ brak długiej historii w pierwszych oknach usuwałby pierwszą zimę ze wspólnego porównania. `sequential_auto.csv` zawiera rzeczywistą ocenę historycznego wyboru auto; `auto_decisions.csv` zapisuje daty ostatnich użytych celów. Pierwsze okna są rozruchem i używają persistence. Nie używamy wyników bieżącego ani przyszłych okien do wyboru modelu.

`interval_strategies.csv` porównuje kalibrację wspólną z zależną od trendu wejściowego. Dla tej drugiej wymagamy co najmniej trzech różnych wcześniejszych dat prognoz; przy niedostatecznej historii stosujemy wspólną pulę. Różne regiony tej samej daty nie są niezależnymi sezonami. Diagnostyka dużej aktywności jest retrospektywna i nie trafia do cech. Nowy wariant pozostaje eksperymentalny do prospektywnego potwierdzenia. [Wyniki 23 okien i ocena selektora](docs/study-results.md).

Otwórz `reports/study/dashboard.html` w przeglądarce. Dashboard działa bez serwera i internetu. Ma filtry choroby, województwa, modelu i horyzontu, historię, prognozy z przedziałami, ranking oraz diagnostykę dużej aktywności. Ranking regionalny korzysta ze wspólnych obserwacji. Brak wyniku jest pokazywany jako brak, nie jako zero.

`freeze` zapisuje niezmienny protokół i migawkę danych. `refresh` pobiera nową publikację i ocenia zapisane prognozy tylko dla tygodni rozpoczynających się po ich faktycznym zapisaniu. Częstsze pobieranie samo nie tworzy niezależnego testu.

### Formatowanie

```powershell
npm ci
npm run format
npm run format:check
python -m pip install ruff==0.17.6
python -m ruff format src tests main.py
python -m ruff format --check src tests main.py
```

Prettier formatuje HTML/CSS/JavaScript dashboardu, Markdown, JSON i workflow YAML. Kod Pythona formatuje Ruff. Wygenerowane dane, raporty i archiwum są wyłączone z formatowania.

Po istotnej rewizji źródła `calibrate` przelicza bank błędów OOS na aktualnym snapshotcie (6 dat co 8 tygodni). Prognoza preferuje ten bank przed starszym benchmarkiem. Metadane zapisują hash danych i konfigurację kalibracji.

[Architektura i budowanie frontendu](docs/frontend.md).
