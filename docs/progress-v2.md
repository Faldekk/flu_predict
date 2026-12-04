# Dziennik wdrożenia v2

## Stan wejściowy
11/11 istniejących testów przeszło przed zmianami. Dane lokalne dostępne. Main d04decc pozostaje bez zmian.

## Etap 1 — interfejs
Przeniesiono models.py do pakietu models; zachowano EpidemicModel, parametry HGB i transformację celu. Dodano baseline, Ridge, opcjonalny LightGBM i SARIMA, listę stałych 16 regionów oraz odrzucanie niekompletnego panelu. Plan plików: implementation-v2.md. Nowe testy interfejsu przechodzą; istniejące 11 testów także.

## Etap 2 — mechanika
SIR/SEIR/SIRS/SEIRS: solve_ivp we frakcjach populacji, licznik nowych zakażeń, tygodniowa agregacja rho*100000*deltaC. Estymowane tylko beta i I0, jawne założenia S0/rho/okresów. Analiza uwarunkowania jakobianu i aktywnych ograniczeń; nieudana kalibracja ma status failed, bez udawanej prognozy. Osiem testów mechanistycznych przeszło: masa, nieujemność, beta=0, brak utraty odporności w SIR, agregacja, obserwacja, deterministyczność, błąd kalibracji.

Ograniczenia: homogeneous mixing, stała wykrywalność w oknie; brak osobnej struktury wieku i historii wariantów. Zakresy odporności i wykrywalności pozostają scenariuszami, nie zweryfikowanymi estymatami biologicznymi. Nie ma jeszcze dowodu przewagi prognostycznej.
