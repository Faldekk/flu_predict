# Model i sposób oceny

## Cel

Prognozujemy zgłoszoną zachorowalność tygodniową na 100 tys. mieszkańców. Jedna instancja modelu uczy się wspólnie wszystkich chorób, regionów i horyzontów. Kategoria choroby i województwo są częścią wejścia modelu.

## Dane

Pobieramy arkusz Tabela 3 z [raportu Centrum e-Zdrowia](https://ezdrowie.gov.pl/portal/home/badania-i-dane/raport-o-chorobach-zakaznych). Każdy rekord opisuje chorobę, województwo, tydzień ISO i zachorowalność.

Manifest zapisuje adres źródła, czas pobrania UTC, SHA256 i ścieżkę pliku względem projektu. Pliki źródłowe trafiają do data/raw, a dane ujednolicone do data/processed/weekly.csv.

Obecny zrzut zawiera 7129 obserwacji. Grypa i COVID-19 mają pełną historię w tym panelu. RSV ma 119 brakujących obserwacji. Brakujące wartości wejściowe uzupełniamy medianą tego samego ośmiotygodniowego okna. Wymagamy obecności ostatniego tygodnia oraz co najmniej czterech rzeczywistych obserwacji. Kolumna missing_lags opisuje liczbę uzupełnień.

Brak etykiety przyszłego tygodnia oznacza pominięcie próbki w ocenie. Stawki wojewódzkie nie są sumowane do liczby zachorowań w kraju.

## Cechy

Dla każdej prognozy wykorzystujemy:

- osiem ostatnich logarytmowanych obserwacji,
- średnie z czterech i ośmiu tygodni,
- zmienność oraz zmianę poziomu,
- poziom w odpowiadającym okresie sprzed 52 tygodni,
- cykliczny zapis pory roku,
- chorobę, województwo i horyzont,
- liczbę uzupełnionych obserwacji.

Cechy wykorzystują dane z datą nie późniejszą niż początek prognozy. Przyszły termin tygodnia jest znany z kalendarza.

## Model

HistGradientBoostingRegressor przewiduje zmianę logarytmu zachorowalności względem ostatniego poziomu.

Konfiguracja:

- 100 iteracji,
- maksymalnie 15 liści,
- co najmniej 40 próbek w liściu,
- learning_rate równe 0,05,
- l2_regularization równe 10,
- stałe ziarno losowe 2026.

Konfigurację wybrano na podstawie najmniejszej średniej WAPE dla trzech chorób w poprzednim porównaniu pojedynczych modeli. Wspólny model punktowy jest następnie dopasowywany do całego panelu.

## Ocena historyczna

Parametry modelu w benchmarku uczone są na etykietach wcześniejszych niż 1 stycznia 2026. Prognozy do oceny powstają z kolejnych dostępnych tygodni 2026. W raporcie są MAE, RMSE, bias, WAPE i błędy dla każdego horyzontu.

Porównania obejmują utrzymanie ostatniej wartości oraz obserwację sprzed 52 tygodni. Dodatni bias oznacza zawyżenie prognoz.

Wybór konfiguracji nastąpił po obejrzeniu wcześniejszych wyników 2026. Wyniki są rozwojowe. Historia pochodzi z aktualnego zrzutu i może zawierać korekty opublikowane później niż analizowane tygodnie. Nie odtworzono historycznych opóźnień raportowania.

## Przedziały prognozy

Przedziały nominalne 90% powstają z historycznych błędów logarytmicznych, osobno dla choroby i horyzontu. Przy aktualnej prognozie kalibracja korzysta z odłożonych ostatnich 16 tygodni. Pomocnicze dopasowanie służy do wyznaczenia szerokości przedziałów, a model punktowy jest douczony na całej dostępnej historii.

W pierwszym benchmarku pokrycie wyniosło około 85% dla grypy, 62% dla COVID-19 i 98% dla RSV. Przedziały wymagają dalszej kalibracji.

## Wyniki i odtwarzalność

reports/model.json zapisuje parametry modelu i skrót danych treningowych. reports/forecast.csv zawiera prognozy, daty, horyzonty, jednostkę i przedziały. reports/backtest_predictions.csv pozwala prześledzić błędy na pojedynczych obserwacjach.

Początek prognozy oznacza ostatni tydzień obserwowany w źródle. Przy opóźnionej publikacji pierwszy horyzont może obejmować tydzień już trwający. Maksimum z reports/peaks.csv dotyczy ośmiu prognozowanych tygodni.
