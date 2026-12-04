# Szersza walidacja i dashboard

## Zakres

23 daty wydania co 4 tygodnie: 2025-01-13–2026-09-21, horyzonty 1–8, wszystkie województwa. Obliczenia wykonano na zamrożonym zbiorze 7129 obserwacji do 2026-11-16. Następnie pobrano 7177 obserwacji do 2026-11-23. Benchmark nie podmieniał wejść podczas obliczeń.

Główna ocena porównuje pięciu ustalonych kandydatów oraz sekwencyjny auto. SARIMA jest dodatkowym porównaniem: wymaganie co najmniej 70 obserwacji powoduje awarie w pierwszych oknach. Jej dołączenie do wspólnego wsparcia usuwałoby zimę 2025. Dla każdej choroby wszystkie modele poniżej oceniono na tych samych celach: Grypa 2944, COVID-19 2944, RSV 2783.

## MAE na wspólnych obserwacjach

| Model                      |   Grypa | COVID-19 |    RSV |
| -------------------------- | ------: | -------: | -----: |
| LightGBM                   | 27,3688 |   5,7204 | 3,3021 |
| HGB                        | 27,9205 |   5,8101 | 3,3258 |
| Persistence                | 41,9046 |   8,9202 | 5,9078 |
| Auto oceniany sekwencyjnie | 34,7294 |   8,6496 | 4,4067 |

LightGBM ma najniższe zbiorcze MAE w tej ocenie. Auto nie poprawił wyników względem jednego ML. Przed każdą datą wyboru selektor widział wyłącznie etykiety wcześniejszych prognoz z target_date < origin. Okna rozruchowe używały persistence. Wynik nie jest oceną wyboru modelu po obejrzeniu przyszłości.

Nie zmieniono automatycznie domyślnego modelu v1. Prognoza auto pozostaje dostępnym eksperymentem. Różnice względem wcześniejszych czterech okien wynikają z innych faz sezonu i zakresu obserwacji, więc poprzedni ranking COVID nie przenosi się automatycznie na szerszy test.

## Przedziały podczas dużej aktywności

LightGBM, porównanie strategii na wspólnych celach:

| Choroba  | Pokrycie pooled | Pokrycie regime | Szerokość pooled / regime | WIS pooled / regime |
| -------- | --------------: | --------------: | ------------------------: | ------------------: |
| Grypa    |          89,18% |          90,59% |           421,17 / 473,47 |       46,21 / 47,40 |
| COVID-19 |          93,90% |          95,12% |           108,02 / 137,38 |        9,46 / 10,37 |
| RSV      |          96,92% |          95,97% |             45,39 / 81,52 |         3,48 / 4,68 |

Regime nie poprawił WIS, a przedziały są szersze. Pozostaje wariantem eksperymentalnym. Domyślna kalibracja nadal używa pooled. Regime jest znany z historycznej zmiany logarytmicznej, bez dostępu do przyszłości. Kwintyl dużej aktywności jest retrospektywną etykietą diagnostyczną, nie wejściem modelu. Pełne wyniki: reports/study/interval_strategies.csv.

Po aktualizacji danych zmienione historyczne cele są usuwane z banku błędów; zachowujemy reszty z niezmienionymi celami. Test integracyjny sprawdza, że pojedyncza rewizja nie usuwa całej poprawnej kalibracji.

## Prognozy prospektywne

Zamrożono protokół i migawkę danych. Nowe prognozy zawierają 384 wiersze. Aktualizacja źródła nie dostarczyła jeszcze tygodni rozpoczynających się po faktycznej dacie wcześniejszego zapisania prognoz. Nie ma więc nowych niezależnych metryk prospektywnych. Polecenie refresh pozwala pobierać kolejne publikacje i oceniać kwalifikujące się tygodnie.

## Dashboard i formatowanie

reports/study/dashboard.html działa lokalnie i offline. Filtry: choroba, region, model, horyzont. Wykres: historia, prognozy i dostępne przedziały. Tabele: wspólne regionalne błędy oraz kalibracja podczas dużej aktywności. HTML/CSS/JavaScript, dokumentację i pliki konfiguracyjne sformatowano Prettierem 3.10.2. Python: Ruff 0.17.6.

## Ograniczenia

Ocena pozostaje rozwojowa: 2026 był wcześniej używany do wyboru parametrów. Nakładające się horyzonty i regionalne fale są skorelowane. 23 daty nie tworzą 23 niezależnych sezonów. Metadane wykrywają zmiany plików podczas opracowywania raportów; modele i ich parametry nie były zmieniane podczas trenowania. Kolejny krok badawczy to ocena na nowych publikacjach przy zamrożonym protokole.

Po rewizji źródła wykonano ponowną kalibrację OOS na bieżącym snapshotcie (6 dat co 8 tygodni). Aktualna prognoza korzysta z osobnego current_calibration_predictions.csv, a główne historyczne porównanie pozostaje opisane pierwotnym hashem danych. Test integracyjny potwierdza pierwszeństwo nowego banku przed starym benchmarkiem.
