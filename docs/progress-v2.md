# Dziennik wdrożenia v2

## Stan wejściowy

11/11 istniejących testów przeszło przed zmianami. Dane lokalne dostępne. Main d04decc pozostaje bez zmian.

## Etap 1 — interfejs

Przeniesiono models.py do pakietu models; zachowano EpidemicModel, parametry HGB i transformację celu. Dodano baseline, Ridge, opcjonalny LightGBM i SARIMA, listę stałych 16 regionów oraz odrzucanie niekompletnego panelu. Plan plików: implementation-v2.md. Nowe testy interfejsu przechodzą; istniejące 11 testów także.

## Etap 2 — mechanika

SIR/SEIR/SIRS/SEIRS: solve_ivp we frakcjach populacji, licznik nowych zakażeń, tygodniowa agregacja rho*100000*deltaC. Estymowane tylko beta i I0, jawne założenia S0/rho/okresów. Analiza uwarunkowania jakobianu i aktywnych ograniczeń; nieudana kalibracja ma status failed, bez udawanej prognozy. Osiem testów mechanistycznych przeszło: masa, nieujemność, beta=0, brak utraty odporności w SIR, agregacja, obserwacja, deterministyczność, błąd kalibracji.

Ograniczenia: homogeneous mixing, stała wykrywalność w oknie; brak osobnej struktury wieku i historii wariantów. Zakresy odporności i wykrywalności pozostają scenariuszami, nie zweryfikowanymi estymatami biologicznymi. Nie ma jeszcze dowodu przewagi prognostycznej.

## Etap 3 — walidacja czasowa

31 testów jednostkowych/integracyjnych przeszło (bez duplikowania testów). Expanding/sliding windows, purge etykiet, porównanie wspólnych obserwacji, MASE z historii, WIS90 i kalibracja wyłącznie na wcześniejszych błędach OOS. Auto ma próg 5% i stabilność między oknami. Testy obejmują zmianę przyszłych wartości, brakujące tygodnie, zerowe mianowniki, pełny panel 384 oraz odrzucanie wyboru opartego na przyszłych celach.

Ograniczenia: nakładające się horyzonty pozostają skorelowane, a liczba sezonów jest mała. Brak wersji historycznych źródła uniemożliwia pełny test czasu publikacji. Początkowe foldy nie mają dostatecznej kalibracji przedziałów; są jawnie puste.

## Etap 4 — benchmark i odtwarzalność

Dodano CLI benchmark/diagnose/sensitivity/forecast --model, CSV i wykresy oraz metadane rzeczywiście użytych danych i konfiguracji. Instalacja pakietu zakończyła się sukcesem, pip check: No broken requirements found. LightGBM 4.7.0 został zainstalowany i sprawdzony jako rzeczywisty estimator. Pełny benchmark 12 modeli, 4 okna co 13 tygodni, uruchomiony na lokalnym snapshotcie e-Zdrowia. Wyniki końcowe poniżej po zakończeniu.

## Etap 5 — hybryda i testy

SEIRS + korekta Ridge/HGB na wcześniejszych resztach OOS; cache współdzielony tylko między identycznymi zbiorami i liczbą wewnętrznych foldów. Testy kontrolują odcięcie etykiet reszt przed origin. Łącznie 36 testów przeszło, w tym rzeczywisty LightGBM, błędy SARIMA i ścieżki obu korekt. Testy kontraktu hybrydy stosują kontrolowane reszty; benchmark rzeczywisty generuje je przez zagnieżdżoną walidację.

## Analiza wrażliwości — rzeczywiste wejścia

RSV, Łódzkie, ostatnia obserwacja 2026-11-16: maksimum horyzontu przy S0=0.3 wyniosło 106.097/100k; przy S0=0.6: 25.526; przy S0=0.85: 12.218. To duża zależność od założeń, nie dowód skutecznej prognozy szczytu. Przedział scenariuszy nie jest przedziałem ufności.

## CI i środowisko

Lock 29 pakietów, test instalacji, setup-python v6, cache pip, pip check, macierz Windows/Linux i Python 3.12–3.14 oraz coverage. Ciężki benchmark uruchamiany osobnym ręcznym workflow. Zdalna macierz nie została uruchomiona lokalnie; nie deklarujemy, że już przeszła. Podstawowe testy nie używają internetu.

## Zakończony benchmark rzeczywisty

Dane: 7129 obserwacji, 2024-01-01–2026-11-16, hash użytego panelu `3597ca79ceeefdd3e59f165079070ba23ac4a5dc8afe1c2d78905e111480f306`.
Daty wydania: 2025-12-22, 2026-03-23, 2026-06-22, 2026-09-21. 12 modeli. Czas całego eksperymentu: 668.27 s. Wspólny zbiór: 1503 cele/model (COVID 512, Grypa 504, RSV 487).

| Model          | COVID-19 MAE | Grypa MAE | RSV MAE |
| -------------- | -----------: | --------: | ------: |
| Persistence    |       2.4057 |   38.4231 |  7.1228 |
| Seasonal naive |      13.6324 |   30.0488 |  4.9280 |
| Ridge          |       5.0120 |   30.0986 |  2.5178 |
| SARIMA         |       2.7880 |   49.3442 |  3.8925 |
| HGB v1         |       3.9615 |   27.8967 |  2.4859 |
| LightGBM       |       3.7975 |   27.5431 |  2.3834 |
| SIR            |       2.8848 |   41.1883 | 25.7634 |
| SEIR           |       2.8285 |   41.0226 | 29.2459 |
| SIRS           |       7.2273 |   53.5695 | 81.0609 |
| SEIRS          |       8.8332 |  111.7740 | 32.0918 |
| SEIRS + Ridge  |     101.4854 |  134.8707 | 39.0946 |
| SEIRS + HGB    |      10.8141 |   80.5084 | 13.3620 |

SARIMA nie uzyskała zbieżności dla jednego regionalnego okna grypy (8 predykcji); te cele usunięto z porównań wszystkich modeli. Dla RSV brakowało 8 wejść i 17 etykiet. Wszystkie pozostałe kalibracje przedziałowe zakończyły się statusem ok. Nie oznacza to identyfikowalności biologicznej ani trafności prognoz.

LightGBM ma najniższe zbiorcze MAE grypy i RSV, persistence COVID. Przewaga LightGBM nad dotychczasowym HGB jest mała (około 1.3% grypa, 4.1% RSV). Konserwatywny selektor nie wybiera go automatycznie, bo poprawa nie jest dostatecznie stabilna między oknami. Auto wybiera głównie persistence, seasonal i Ridge, a jeden horyzont COVID SARIMA. Domyślnego HGB nie zastąpiono bezpośrednio bardziej złożonym modelem.

Przedziały nie są dostępne w pierwszym, zimowym oknie. Ich coverage i WIS dotyczą innych obserwacji niż pełne MAE; wysoki coverage w późniejszych, spokojniejszych okresach nie dowodzi kalibracji podczas szczytu.

Pierwszy pełny eksperyment wykonywano z roboczego drzewa w trakcie wdrażania raportowania. Metadane zapisują ten stan jako zmodyfikowany; nie należy traktować go jako uruchomienia z czystego zamrożonego commita. Kolejne uruchomienia zapisują hash kodu na początku i wykrywają jego zmianę podczas eksperymentu. Matematyka porównywanych modeli nie była zmieniana podczas przebiegu.

## Stan końcowy testów

38/38 testów przeszło, w tym integralność prognoz i odcięcie już rozpoczętych tygodni w ocenie prospektywnej. Pokrycie jednostkowe około 62%; raport nie obejmuje subprocessów CLI ani osobno uruchomionego pełnego benchmarku. Instalacja pakietu i pip check przeszły. Zdalna macierz CI pozostaje do uruchomienia po pushu.

Pozostałe prace badawcze: nowe niezależne sezony i historyczne wersje publikacji; lepszy model raportowania i opóźnień; identyfikowalna kalibracja scenariuszy odporności; potwierdzenie przewagi na prospektywnych prognozach. Dashboard i materiały publikacyjne dopiero po tej weryfikacji. Nie przedstawiamy bieżącego prototypu jako gotowego zwalidowanego narzędzia klinicznego.
