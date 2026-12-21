# Frontend obserwatorium

## Podział odpowiedzialności

- `src/epidemiologia/web/dashboard.html`: struktura dokumentu, nawigacja, karty i CSS responsywny.
- `src/epidemiologia/web/dashboard.js`: wybór danych, filtry, wykres SVG, tabele, eksport i menu mobilne.
- `src/epidemiologia/dashboard.py`: odczyt raportów i osadzenie danych oraz zasobów w pojedynczym HTML.

Gotowy `reports/study/dashboard.html` działa offline. Rozdzielenie źródeł nie powoduje dodatkowych żądań sieciowych. Zasoby JS/HTML są dołączane do instalowanego pakietu. Dane raportów pozostają lokalne.

## Projekt wizualny

Inspiracja: [kolekcja dashboardów Design4Users](https://design4users.com/dashboard-design-concepts/). Interfejs używa bocznej nawigacji, jasnych kart analitycznych, kobaltowych i turkusowych akcentów oraz dużego wykresu. Nie zawiera danych demonstracyjnych ani sugerowanych ocen klinicznych. Ikony i wykresy są elementami interfejsu, nie obrazami zastępującymi działające komponenty.

## Kontrakt danych

Historia bieżąca i zamrożona historia benchmarku są rozdzielone. Zakładka „Trendy” pokazuje bieżącą historię i osobne prognozy przyszłości modeli: ostatnia wartość, sezonowy, Ridge, HGB i LightGBM, a także prognozę Auto. Każde uruchomienie `python main.py dashboard` przelicza warianty na aktualnym lokalnym zbiorze i zapisuje je w `reports/study/model_forecasts.csv`, bez nadpisywania prognozy Auto. Przyszłość oznacza 1–8 tygodni po ostatniej obserwacji, a niekoniecznie po dzisiejszej dacie, jeśli źródło jest opóźnione. Historyczne modele w zakładce testów korzystają z obserwacji tej samej wersji danych co ich błędy. Maksimum prognozy dotyczy jedynie najbliższych ośmiu tygodni.

MAE, bias i ranking regionalny są obliczane z tych samych wspólnych celów dla wskazanej choroby, regionu i horyzontu. Pokrycie liczymy tylko tam, gdzie przedział jest dostępny. Tabela strategii kalibracji obejmuje wszystkie regiony i horyzonty wybranej choroby; jej zakres jest opisany w interfejsie.

Zero jest obserwacją. Brak danych jest prezentowany jako brak, bez zastępowania zerem. JSON nie może zamknąć elementu script; wartości danych wstawiane do DOM używają textContent. Eksport CSV dotyczy wybranego widoku i zawiera oznaczenie źródła danych.

## Budowanie i sprawdzanie

```powershell
python main.py dashboard
npm run format
npm run format:check
node --check src/epidemiologia/web/dashboard.js
python -m unittest discover -s tests -p test_dashboard.py -v
```

Weryfikacja obejmuje kontrakt komponentów, kompletność osadzenia zasobów, zachowanie danych i ich wersji, poprawność JSON oraz sprawdzenie interakcji w przeglądarce. Pliki źródłowe formatuje Prettier; Python formatuje Ruff. Przebudowa frontendu nie wymaga trenowania modeli.

## Weryfikacja wdrożenia

48 testów Pythona przeszło. Prettier, Ruff i node --check przeszły. Przeglądarka: sprawdzono szerokości 1440 i 390 px, zmianę choroby/modelu/horyzontu, mobilne menu i nawigację, fokus podpowiedzi na wykresie oraz rzeczywisty eksport CSV z jednostkami i oznaczeniem snapshotu. Konsola nie zgłosiła błędów JavaScript. Sumy SHA-256 forecast.csv i sequential_auto.csv są identyczne jak przed zmianą frontendu.
