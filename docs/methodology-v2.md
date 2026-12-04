# Metodologia i granice interpretacji v2

## Dane i jednostki

Centrum e-Zdrowia, arkusz Tabela 3: zgłoszone przypadki na 100 tys. mieszkańców w tygodniu ISO. Są to przypadki raportowane, a nie liczba wszystkich zakażeń ani liczba aktualnie zakaźnych osób. Plik źródłowy i jego hash pozostają w manifest.json. Brak danych nie oznacza zera. Brakujące cele nie są imputowane; medianowa imputacja wejściowego okna ML jest oznaczana cechą missing_lags.

Modelowanie używa tygodnia obserwacji jako etykiety poniedziałkowej. Zakłada, że cały ten tydzień jest już dostępny przy sporządzaniu prognozy. Faktyczna data publikacji może być późniejsza. Ocena historyczna korzysta z obecnie dostępnej, potencjalnie zrewidowanej historii. Nie jest rekonstrukcją informacji publikowanych wówczas.

## Modele wspólnego interfejsu

fit(samples, history), predict(samples), configuration(). Parametry i transformacja celu HGB z v1 są zachowane. Baseline persistence i seasonal korzystają z tych samych wejść. Seasonal szuka tygodnia odległego o 52 tygodnie; przy braku obserwacji używa poziomu ostatniego tygodnia, zgodnie z v1.

Ridge i HGB modelują log1p(y_future)-log1p(y_last). Cechy obejmują 8 lagów, średnie i tempo, znaną fazę roku, chorobę i region. SARIMA używa log1p(y), specyfikacji (0,1,1)(0,1,0,52), 156 ostatnich tygodni i jawnej kontroli zbieżności. Nie wybieramy jej rzędu na zewnętrznym oknie. LightGBM jest opcjonalny; bez biblioteki raportujemy niepowodzenie, nie podmieniamy modelu.

## Modele przedziałowe

S,E,I,R są frakcjami populacji, N=1. Dla SEIRS:

    new = beta(t)*S*I
    dS = -new + omega*R
    dE = new - sigma*E
    dI = sigma*E - gamma*I
    dR = gamma*I - omega*R
    dC = new

C jest dodatkowym licznikiem nowych zakażeń, nie częścią sumy populacji. Obserwacja tygodniowa to 100000*rho*(C(t+7)-C(t)). Model nie porównuje danych z I. SIR/SEIR mają omega=0, SIR/SIRS nie mają przedziału utajonego. SEIRS ma sezonową beta; pozostałe modele są kontrolami bez sezonowości. Beta może mieć jawny ograniczony trend beta_trend; nie estymujemy informacji o przyszłych wariantach.

Kalibracja używa do 16 tygodni, wymaga 8 obserwacji, estymuje beta i początkowe I. Początkowe E wynika z relacji gamma/sigma, S jest założeniem, R uzupełnia sumę do 1. Nie estymujemy jednocześnie rho/S0/okresów i beta. Ograniczenia, uwarunkowanie jakobianu, aktywne granice i niepowodzenia trafiają do model_diagnostics.csv. Uwarunkowanie jest lokalną wskazówką, nie pełnym dowodem identyfikowalności.

Układ solve_ivp ma kontrolę nieujemności i sumy frakcji; ustawienia tolerancji są stałe. Prognoz z niezbieżnej kalibracji nie przedstawiamy jako udanych. Analiza sensitivity zmienia jeden stały parametr i ponownie dopasowuje beta/I0. To scenariusze, nie przedział ufności parametru.

## Uzasadnienie biologiczne i źródła

- [Shaman i Karspeck, 2012, Forecasting seasonal outbreaks of influenza](https://pubmed.ncbi.nlm.nih.gov/23184969/) uzasadniają badanie mechanistycznego prognozowania sezonowej grypy. Nasza implementacja nie jest replikacją ich systemu asymilacji danych.
- [CDC: grypa](https://www.cdc.gov/flu/about/index.html) opisuje zakaźność przed wystąpieniem objawów i przez kilka kolejnych dni. Wartość infectious_days=5 jest roboczą aproksymacją, nie indywidualnym czasem klinicznym.
- [CDC: RSV](https://www.cdc.gov/rsv/causes/) podaje zwykle 3–8 dni zakaźności. Przyjmujemy scenariusz 6 dni; dłuższe zakażenia niemowląt i osób z niedoborami odporności nie są osobno odwzorowane.
- [CDC: obraz kliniczny COVID-19](https://www.cdc.gov/covid/hcp/clinical-care/covid19-presentation.html) wskazuje zmienność inkubacji między wariantami. Inkubacja nie jest latencją.
- [CDC Yellow Book: COVID-19](https://www.cdc.gov/yellow-book/hcp/travel-associated-infections-diseases/covid-19.html) opisuje transmisję przedobjawową. Latent_days=2 i infectious_days=6 są scenariuszem efektywnego modelu populacyjnego.
- [SciPy solve_ivp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html): dokumentacja numerycznej integracji.

Efektywne okresy odporności (180–365 dni), amplitudy, S0=0.6 i rho=0.15 NIE są zweryfikowanymi oszacowaniami dla polskich województw. Są jawnymi założeniami poddawanymi analizie wrażliwości. Nie utożsamiamy ich z czasem odporności konkretnej osoby. Dryf antygenowy i reinfekcje są jedynie uproszczone do utraty odporności. Brak danych o wariantach, wieku i szczepieniach uniemożliwia wiarygodne dodanie tych mechanizmów jako identyfikowalnych parametrów. Nie modelujemy osobno opóźnień zgłoszeń; ocena nie obejmuje nieznanych historycznych wersji publikacji.

Konfiguracje src/epidemiologia/configs/*.yaml zawierają JSON zgodny z YAML 1.2. Są instalowane jako zasoby pakietu; nie potrzebują dodatkowego parsera.

## Walidacja i kalibracja

Expanding window: jedna wspólna data wydania w każdym foldzie, horyzonty 1–8. Wszystkie etykiety treningowe mają target_date < origin. Opcjonalne sliding_weeks odcina stare wejścia treningowe. Nie ma losowego mieszania tygodni. Domyślne cztery okna oddziela 13 tygodni, by objąć różne fazy roku. Zmiana liczby okien nie tworzy nowych niezależnych sezonów.

Przedziały wykorzystują wyłącznie błędy z poprzednich foldów, których cele są już wcześniejsze niż origin. Liczymy abs(log1p(target)-log1p(prediction)); kwantyl rzędu ceil((n+1)*0.9), minimum 10 reszt choroba/model/horyzont. Przy niedostatecznej historii przedział pozostaje pusty i raportujemy liczebność. Silne zależności czasowe wykluczają automatyczne przypisywanie gwarancji conformal coverage.

Kalibracja prognoz przyszłych korzysta z zapisanych predykcji benchmarku. Raport z innymi/re-widowanymi wartościami celów nie jest używany do kalibracji. Konfiguracje i źródła wymagają kontroli wersji przy zmianie modeli.

Hybryda: max(0, SEIRS + residual_model). Reszty pochodzą z wewnętrznych trzech purged walk-forward folds przed datą zewnętrznej prognozy. Nie trenujemy korekty na dopasowaniu in-sample SEIRS. Sprawdzamy Ridge oraz HGB bez strojenia ich na zewnętrznym oknie.

Wybór auto wymaga persistence i co najmniej trzech okien. Kolejny model musi poprawiać średni MAE o 5% i wygrywać w co najmniej 2/3 okien; kolejność faworyzuje prostsze modele. Jeśli dostępne co najmniej 32 przedziały wykazują coverage <70%, kandydat jest odrzucany. To jawna heurystyka rozwojowa, nie formalny test statystyczny ani gwarancja optymalnego modelu. Koszt jest raportowany, a złożoność uwzględnia kolejność modeli. Oddzielnych modeli na województwo nie wybieramy.

## Metryki i wsparcie porównań

MAE, RMSE i bias w przypadkach /100k; dodatni bias oznacza przeszacowanie. WAPE = sum(abs(error))/sum(target). MASE skaluje błąd średnią bezwzględną różnicą sezonową (lag 52) z historii przed foldem. Zerowy lub niedostępny mianownik daje NaN i osobno liczbę dostępnych MASE.

WIS90 = (0.5*abs(y-point)+0.05*IS90)/1.5, gdzie IS90=upper-lower+20*(lower-y)+ +20*(y-upper)+. Raport dotyczy jednego poziomu przedziału i traktuje prognozę punktową jako przybliżenie mediany; nie jest pełnym wielokwantylowym WIS. Raportujemy coverage i szerokość tylko dla dostępnych przedziałów oraz ich liczbę.

Główne tabele porównują wspólne skończone predykcje wszystkich dostępnych modeli. Całkowicie niedostępny model ma status niepowodzenia i nie usuwa całego porównania. Częściowe awarie zmniejszają wspólny zbiór, dlatego tabelę należy czytać wraz z success_rate, missing_inputs oraz surowymi predykcjami. Dla 16 regionów oczekujemy zawsze 128 prognoz na chorobę/fold.

Peak timing i magnitude opisują maksimum w ośmiotygodniowym oknie. Oznaczamy maksimum na jego brzegu. Nie ogłaszamy szczytu całej fali na podstawie tak krótkiego okna.

## Diagnostyka i prospektywna ocena

Diagnose porównuje wspólny i osobny HGB dla chorób, mały/duży HGB, ablation sezonowości/trendu, Ridge o stałych alpha i trzy długości historii. Nie zmienia automatycznie konfiguracji na podstawie tych wyników. Luka trening–walidacja może też wynikać z distribution shift.

Rok 2026 był już wielokrotnie oglądany. Wszystkie obecne benchmarki są rozwojowe. Prognozy v2 zapisują kopie w prospective z hashem; nowe obserwacje opublikowane po zamrożeniu konfiguracji mogą służyć do przyszłej oceny. Sam zapis historycznej prognozy z dzisiejszą datą nie czyni jej prospektywną. Pełny, niezależny test wymaga nowych publikacji danych i zamrożenia procedury przed nimi.
