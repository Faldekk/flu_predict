# Plan wdrożenia v2 i audyt

Stan bazowy: d04decc; branch feature/epidemiology-v2. Main pozostaje bez zmian.

## Audyt

- models.py: jeden HGB, brak interfejsu innych modeli; zachowujemy parametry i transformację celu.
- pipeline.py: pojedynczy podział 2026, brak wspólnego wsparcia predykcji i prospektywnej oceny.
- features.py: cechy korzystają wyłącznie z historii; zachowujemy ten kontrakt.
- data.py: dane to zgłoszona tygodniowa zapadalność /100k, nie stan I. Brak wersji historycznych publikacji.
- forecast: oczekiwane regiony muszą pochodzić ze stałej listy 16 województw.
- CI: setup-python v5, jedna wersja; brak instalacji pakietu i coverage.
- Lokalny nieśledzony epidemiologia/**main**.py odwołuje się do nieistniejącego workflow; zachowany bez zmian.
- Dane lokalne dostępne: snapshot 2024–2026. Rok 2026 był używany przy wyborze HGB.

## Etap 1 — interfejs i zgodność

- models/base.py: wspólny fit(samples, history), predict(samples), configuration().
- models/machine_learning.py: przeniesienie EpidemicModel bez zmiany matematyki.
- models/baseline.py: persistence, seasonal; models/**init**.py: rejestr i alias zgodności.
- data.py, pipeline.py: jawna lista regionów i kontrola kompletnego panelu.
- tests/test_models.py: kompatybilność modeli; istniejące testy pozostają.

## Etap 2 — dynamika

- configs/*.yaml: jawne założenia i zakresy wrażliwości z odnośnikami.
- models/compartmental.py: solve_ivp dla SIR/SEIR/SIRS/SEIRS, skumulowane nowe zakażenia, fit beta i I0.
- docs/methodology-v2.md: jednostki, źródła, ograniczenia identyfikowalności; bez udawania identyfikacji odporności lub wykrywalności.
- tests/test_mechanistic.py: zachowanie masy, nieujemność, beta=0, omega=0, agregacja i błędy kalibracji.

## Etap 3 — walidacja

- validation/walk_forward.py: expanding/sliding, purge etykiet, identyczne origin i target, OOS cache.
- validation/metrics.py: MAE/RMSE/WAPE/MASE/bias, WIS, coverage, szerokość, szczyty.
- validation/calibration.py: wyłącznie wcześniejsze dostępne błędy OOS, empiryczne przedziały.
- validation/overfitting.py: luki train/valid, learning curves, ablation i złożoność.
- experiments.py: raporty CSV, konfiguracja, SHA danych użytych, commit, wersje, daty, seed.

## Etap 4 — modele i benchmark

- models/statistical.py: Ridge i SARIMA; ML: opcjonalny LightGBM.
- cli.py: benchmark/diagnose/sensitivity, wybór choroby i modelu; stary forecast/backtest pozostają.
- porównania na wspólnych skończonych obserwacjach, niepowodzenia raportowane osobno.
- opcjonalne biblioteki nie blokują bazowego środowiska; model niedostępny raportowany, nie zastępowany innym.

## Etap 5 — hybryda i wybór

- models/hybrid.py: korekta Ridge/HGB na wcześniejszych prognozach SEIRS OOS.
- validation/selection.py: wybór choroba/horyzont tylko z wcześniejszych wyników; próg stabilnej przewagi.
- forecast auto odrzuca raporty obejmujące przyszłe etykiety, ponownie kalibruje na danych historycznych.

## Etapy końcowe

- tests/test_integration.py: syntetyczny panel 3×16×8, brak internetu, CLI i błędy.
- .github/workflows/tests.yml: Python matrix, setup v6, cache, pip check, instalacja, coverage.
- workflow benchmark ręczny, oddzielony od CI; requirements lock i README.
- wykresy diagnostyczne jako artefakty raportu; dashboard dopiero po wiarygodnym benchmarku.
- konfigurację zamrażamy przed nowymi danymi; ponowna ocena 2026 pozostaje rozwojowa.

Po każdym etapie: testy, logiczny commit, zapis rzeczywistych wyników i ograniczeń w docs/progress-v2.md.
