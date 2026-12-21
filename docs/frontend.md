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

52 testy Pythona przeszły. Przeglądarka: sprawdzono 288 kombinacji modeli, chorób i województw, porównanie kilku modeli, zmianę horyzontu do 3 i 1 tygodnia, punkty porównania na jeden tydzień oraz rzeczywisty eksport CSV (3 modele × 3 tygodnie). Konsola nie zgłosiła błędów JavaScript. Wszystkie 384 prognozy Auto są identyczne z odpowiednimi wierszami modeli bazowych z tego samego przebiegu. Dane i prognozy zostały zaktualizowane; dawne sumy kontrolne nie dotyczą obecnych wyników.

## Aktualizacja i ocena przyszłości

`python main.py dashboard --refresh-data` pobiera aktualny oficjalny arkusz, ocenia dawne zapisane prognozy, przelicza pięć modeli i składa Auto z ich aktualnych wyników. `python main.py refresh` wykonuje ten sam pełny przebieg. Bez flagi dashboard używa danych lokalnych. Auto zachowuje wybory z walidacji `model_selection.json`; bez takiej konfiguracji jawnie stosuje ostatnią wartość. Wybory nie mogą korzystać z etykiet późniejszych niż początek prognozy.

Na Trendach zakres 1–N faktycznie skraca krzywe i eksport do N tygodni, a karty błędów historycznych oraz ocena prospektywna dotyczą dokładnie horyzontu +N. Domyślne N to 8. Pola porównawcze pozwalają nakładać kilka modeli na wspólną oś, z legendą i podpowiedziami. Przedział i maksimum dotyczą modelu głównego.

Baner podaje datę obserwacji, liczbę dni od początku tygodnia i datę przeliczenia modeli. Po 14 dniach oznacza opóźnienie źródła; odświeżenie nie gwarantuje nowszej publikacji.

Prognozy wszystkich modeli i Auto są zapisywane w niezmiennych plikach `reports/study/prospective/`, z datą wydania i hashem integralności. Powtórzenie identycznej prognozy nie zmienia pierwotnej daty wydania. Ocena dopuszcza tylko cele po dniu wydania, po pojawieniu się rzeczywistych obserwacji. Różne wydania są osobnymi decyzjami i mogą dotyczyć tego samego tygodnia docelowego. Karta na stronie pokazuje liczbę ocen, MAE, RMSE i bias dla wybranego regionu, choroby, modelu i horyzontu. Brak oceny oznacza oczekiwanie na obserwacje, a nie zerowy błąd. Cele pochodzą z bieżącego źródła i mogą być rewidowane.
