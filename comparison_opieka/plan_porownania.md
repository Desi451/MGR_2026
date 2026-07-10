# Plan i Analiza Porównawcza: `opieka.pdf` vs `opieka_v2.pdf`

Niniejszy dokument przedstawia plan i szczegółową analizę porównawczą zawartości tekstowej dwóch dokumentów specyfikacji przetargowej (OPZ):
1. **[opieka.pdf](file:///d:/MGR_2026/x_Dastaset_pipeline/1.pdf/data/opieka.pdf)** (Wersja 1)
2. **[opieka_v2.pdf](file:///d:/MGR_2026/x_Dastaset_pipeline/1.pdf/data/opieka_v2.pdf)** (Wersja 2)

Oraz odpowiedź na pytanie, czy generowanie wymagań za pomocą skryptu **[generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py)** może dać dwa zupełnie inne pliki wynikowe.

---

## 1. Metryki Porównawcze Dokumentów Źródłowych

Po ekstrakcji i oczyszczeniu tekstu z obu plików PDF otrzymano następujące parametry:

| Parametr | `opieka.pdf` (Wersja 1) | `opieka_v2.pdf` (Wersja 2) | Różnica / Zmiana |
| :--- | :--- | :--- | :--- |
| **Liczba stron** | 77 | 99 | **+22 strony** (+28.5%) |
| **Liczba znaków (tekst surowy)** | 211 351 | 271 720 | **+60 369 znaków** (+28.6%) |
| **Liczba znaków (oczyszczony)** | 206 536 | 262 730 | **+56 194 znaków** (+27.2%) |
| **Liczba fragmentów (chunków)** | 231 | 296 | **+65 fragmentów** (+28.1%) |

---

## 2. Kluczowe Różnice w Wymaganiach Funkcjonalnych

Analiza struktury obu dokumentów wykazała, że wersja `opieka_v2.pdf` stanowi znaczące rozszerzenie zakresu przedmiotowego zamówienia o system klasy **ERP**.

### A. Nowe Moduły w Wykazie Licencji (Tabela 1)
W tabeli licencyjnej dodano **8 nowych modułów systemowych** należących do klasy **System ERP**:
1. **Finanse – Księgowość** (Moduł nr 21 w v2)
2. **Koszty** (Moduł nr 22 w v2)
3. **Kasa** (Moduł nr 23 w v2)
4. **Kadry – Płace** (Moduł nr 24 w v2)
5. **Środki trwałe** (Moduł nr 25 w v2)
6. **Gospodarka magazynowa** (Moduł nr 26 w v2)
7. **Grafik** (Moduł nr 27 w v2)
8. **BI (Business Intelligence)** (Moduł nr 28 w v2)

*Uwaga:* Moduł **EOD (EZD)**, który w wersji 1 figurował samodzielnie jako pozycja 21 (System EOD), w wersji 2 został przyporządkowany do klasy **System ERP** jako pozycja 29.

### B. Opis Funkcjonalny Modułów ERP
W `opieka_v2.pdf` od strony 50 (linia 3302 w wyekstrahowanym pliku tekstowym z nowymi liniami) dodano obszerną, **22-stronicową sekcję** opisującą minimalne wymagania funkcjonalne dla poszczególnych modułów ERP (od ogólnych założeń bazy danych, przez księgowość, środki trwałe, aż po Business Intelligence). Sekcja ta nie istnieje w `opieka.pdf`.

### C. Zmiany w Umowie Serwisowej (SLA)
Dodanie systemu ERP wymusiło podział i modyfikację warunków serwisu (strona 97/98 w v2):
* **Dla Systemu HIS**: Godziny wsparcia to nadal **7:00 – 18:00** w Dni Robocze, zgłoszenie do godz. 16:00.
* **Dla Systemu ERP**: Dodano nowe godziny wsparcia **7:00 – 15:00** w Dni Robocze, a zgłoszenia telefoniczne realizowane tego samego dnia muszą wpłynąć do godziny **13:00**.

---

## 3. Czy uruchomienie `generate_req.py` może dać dwa kompletnie różne pliki?

**Tak, pliki wynikowe będą się diametralnie różnić.** Wynika to z czterech niezależnych czynników technicznych w architekturze potoku:

### A. Różnice we wsadzie (Input Data)
Wersja `opieka_v2.pdf` zawiera opis zupełnie nowych funkcjonalności ERP, które wygenerują setki dodatkowych wymagań (User Stories i Acceptance Criteria), których całkowicie brakuje w pliku `req_opieka.json`.

### B. Przesunięcie Granic Podziału Tekstu (Chunking Shift)
Skrypt [PDF_to_txt.py](file:///d:/MGR_2026/x_Dastaset_pipeline/1.pdf/PDF_to_txt.py) dzieli tekst na części w zależności od liczby stron:
$$\text{Liczba chunków} = \text{Strony} \times 3$$
* Dla `opieka.pdf` (77 stron) daje to **231 chunków**.
* Dla `opieka_v2.pdf` (99 stron) daje to **296 chunków**.

Z powodu różnej liczby części, ten sam fragment tekstu (np. dotyczący Izby Przyjęć) trafi do zupełnie inaczej odciętych chunków. W rezultacie LLM otrzyma inne konteksty wejściowe, co zmusi go do wygenerowania innych historyjek i kryteriów akceptacji, nawet dla identycznych fragmentów HIS.

### C. Losowość Modelu (Stochastyczność)
Skrypt [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py) ma domyślnie ustawioną temperaturę **`1.0`** (`--temperatura 1.0`) oraz nie definiuje parametru `seed` dla API OpenAI. Oznacza to, że każde kolejne uruchomienie skryptu (nawet na tym samym pliku) da odmienne sformułowania i zestawy kryteriów akceptacji.

### D. Filtr Anty-halucynacyjny
Stochastyczne generowanie sprawia, że LLM może w niektórych próbach użyć zakazanych słów (np. "baza danych SQL", "Active Directory", "REST API"), co spowoduje odrzucenie całego wymagania przez funkcję `waliduj_wymaganie()`. W innym przebiegu LLM może opisać to bez zakazanych słów (np. "trwały magazyn danych"), i wymaganie przejdzie walidację. Zmienia to ostateczną liczbę i postać wymagań w pliku JSON.

---

## 4. Plan Przeprowadzenia i Weryfikacji Porównania (Comparison Workflow)

1. **Przygotowanie środowiska i plików wejściowych**:
   * Wygenerowano plik [opieka_v2.txt](file:///d:/MGR_2026/x_Dastaset_pipeline/1.pdf/output/opieka_v2.txt) (296 chunków) przy użyciu funkcji `process_pdf` z [PDF_to_txt.py](file:///d:/MGR_2026/x_Dastaset_pipeline/1.pdf/PDF_to_txt.py).
   * Utworzono katalog roboczy [comparison_opieka](file:///d:/MGR_2026/comparison_opieka/) do przechowywania danych analitycznych.
   
2. **Generowanie Wymagań (opcjonalnie, z kontrolą kosztów)**:
   * Aby porównać wygenerowane wymagania, należy uruchomić generator dla domeny `opieka_v2`. Ze względu na brak wpisu `opieka_v2` w słowniku `DOMENY` w [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py), zaleca się tymczasową zmianę konfiguracji wejściowej lub uruchomienie z parametrami przekierowania wejścia/wyjścia.
   * *Rekomendacja:* Ustawienie temperatury na `0.0` celem zminimalizowania losowości LLM podczas testów porównawczych.

3. **Weryfikacja różnic w plikach JSON**:
   * Skrypt analityczny zliczający unikalne historyjki, słowa kluczowe oraz mapujący pokrycie wymagań HIS vs ERP.
