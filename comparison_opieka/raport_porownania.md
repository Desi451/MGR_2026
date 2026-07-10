# Raport Porównawczy: `opieka.pdf` (v1) vs `opieka_v2.pdf` (v2)

Niniejszy raport zawiera szczegółową analizę różnic semantycznych, funkcjonalnych i technicznych pomiędzy surowymi dokumentami Opisu Przedmiotu Zamówienia (OPZ):
1. **[opieka.pdf](file:///d:/MGR_2026/x_Dastaset_pipeline/1.pdf/data/opieka.pdf)** – wersja podstawowa (HIS + EOD)
2. **[opieka_v2.pdf](file:///d:/MGR_2026/x_Dastaset_pipeline/1.pdf/data/opieka_v2.pdf)** – wersja rozszerzona (HIS + ERP + EOD)

---

## 1. Analiza Metryczna i Przepływ Struktury Dokumentów

Dokumenty wykazują zasadnicze różnice w objętości i rozkładzie treści. Poniższa tabela przedstawia mapowanie fizycznych sekcji w obu plikach tekstowych (po ekstrakcji layoutowej):

| Sekcja OPZ | `opieka.pdf` (v1) | `opieka_v2.pdf` (v2) | Różnice i status funkcjonalny |
| :--- | :--- | :--- | :--- |
| **Metadane (Strony / Znaki)** | 77 stron / 211 351 znaków | 99 stron / 271 720 znaków | **+22 strony / +60 369 znaków** w v2 |
| **Liczba chunków (części)** | 231 chunków | 296 chunków | **+65 chunków** w v2 (podział $Strony \times 3$) |
| **Definicje i Licencje** | Strony 1–6 (od 0 do ~23 000 znaków) | Strony 1–6 (od 0 do ~23 500 znaków) | Dodano definicję systemu ERP oraz 8 modułów ERP do Tabeli nr 1 |
| **Wymagania HIS (Wersja Medyczna)** | Strony 7–49 (do indexu ~133 500) | Strony 7–51 (do indexu ~134 200) | **Brak istotnych zmian funkcjonalnych**. Te same 20 modułów. Zmiana formatowania wypunktowań (`-` na `•`). |
| **System ERP (Wersja Administracyjna)**| **Nie występuje** | Strony 51–71 (od indexu 134 224 do 192 361) | **Nowa sekcja: 58 137 znaków**. Pełne wymagania funkcjonalne dla 8 modułów ERP. |
| **Elektroniczny Obieg (EOD / EZD)** | Strony 50–70 (od indexu 133 502 do 192 895) | Strony 71–91 (od indexu 192 361 do 252 326) | **Prawie identyczny tekst (~60k znaków)**. W v2 dodano wymóg integracji EOD z systemem ERP. |
| **Wdrożenie / SLA / Gwarancje** | Strony 70–77 (od indexu 192 895 do końca) | Strony 91–99 (od indexu 252 326 do końca) | **Rozszerzenie o ~3 000 znaków** w v2 w celu zdefiniowania SLA dla Systemu ERP. |

---

## 2. Szczegółowe Różnice Funkcjonalne (Delta Specyfikacji)

### A. Zakres Systemu ERP (Dodany w v2)
Wersja `opieka_v2.pdf` nakłada obowiązek wdrożenia pełnego systemu administracyjnego (ERP), obejmującego moduły:
* **Finanse – Księgowość**: wielopoziomowe plany kont do 30 znaków, dzienniki cząstkowe, kontrola podwójnego zapisu, obsługa transakcji VAT.
* **Koszty**: rozliczanie kosztów na Ośrodki Powstawania Kosztów (OPK), kalkulacje procedur medycznych.
* **Kasa**: ewidencja dokumentów KP/KW, raporty kasowe.
* **Kadry – Płace**: ewidencja umów o pracę, kontraktów cywilnoprawnych, naliczanie składek ZUS i podatków, deklaracje PFRON.
* **Środki trwałe**: amortyzacja, plany umorzeń, inwentaryzacja.
* **Gospodarka magazynowa**: dokumenty PZ, WZ, RW, MM, obsługa kodów kreskowych, minimalne stany magazynowe.
* **Grafik**: planowanie czasu pracy personelu medycznego z weryfikacją norm odpoczynku i kodeksu pracy.
* **BI (Business Intelligence)**: wielowymiarowe analizy KPI, raportowanie rentowności oddziałów.

### B. Integracja EOD (EZD) z ERP (Dodany w v2)
W sekcji dotyczącej Systemu Elektronicznego Obiegu Dokumentów (SEOD) w wersji v2 dodano dedykowane wymagania integracyjne:
* *„Przedmiotem zamówienia jest w zakresie Elektronicznego Obiegu Dokumentów jest wdrożenie Systemu do Elektronicznego Obiegu Dokumentów i Automatyzacji Procesów Biznesowych (SEOD) **wraz z integracją z dostarczanym systemem ERP**.”*
* Dodano zapis o konieczności automatycznego przesyłania dekretów księgowych faktur z EOD bezpośrednio do rejestrów FK w ERP.

### C. Zmiana Zakresu Migracji Danych (Dodany w v2)
W sekcji 2.3 (*Migracja danych*) zaszła istotna zmiana technologiczna i biznesowa:
* **Wersja v1**: Wymaga migracji danych medycznych z systemu **Comarch Optimed-STD** (HIS).
* **Wersja v2**: Oprócz migracji z HIS, dodaje obowiązek migracji danych finansowo-kadrowych z systemu **Asseco Infomedica** (stary system ERP):
  * *„...w zakresie systemu HIS z systemu Comarch Optimed-STD oraz w zakresie systemu ERP z systemu Asseco Infomedica”*
  * Wskazano minimalny zakres migracji ERP: dane osobowe pracowników (aktualnych i archiwalnych), dane środków trwałych, słowniki księgowe.

### D. Warunki Serwisu i SLA (Zmiana w v2)
Ze względu na specyfikę pracy działów administracyjnych, warunki serwisu dla systemu ERP zostały zdefiniowane odrębnie od HIS:
* **System HIS**: Wsparcie w godzinach **7:00 – 18:00**, zgłoszenia do 16:00.
* **System ERP**: Wsparcie w godzinach **7:00 – 15:00**, zgłoszenia do 13:00.

---

## 3. Dlaczego Skrypt `generate_req.py` Wygeneruje Inne Pliki?

Uruchomienie skryptu [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py) na obu plikach da diametralnie inne wyniki z powodów architektonicznych:

1. **Efekt Przesunięcia Chunków (Chunking Shift)**:
   Tekst jest dzielony na segmenty przybliżonej długości na podstawie całkowitej liczby stron ($Strony \times 3$). Ponieważ wersja v1 ma 77 stron (231 chunków), a wersja v2 ma 99 stron (296 chunków), granice podziału zdań wypadną w zupełnie innych miejscach. LLM otrzyma inne fragmenty w promptach wejściowych, co zmieni formę i podział historyjek użytkownika, nawet dla w 100% identycznych rozdziałów (np. Izba Przyjęć).
2. **Domyślna Temperatura Generacji (1.0)**:
   Wysoka temperatura generacji bez podanego ziarna (`seed` w API OpenAI) oznacza dużą losowość modelu. Każde uruchomienie (nawet na tym samym pliku) da inną strukturę i słownictwo w JSON.
3. **Filtrowanie Technologiczne**:
   Przez losowość generacji, model może w jednym uruchomieniu użyć zakazanych słów (np. *„baza danych SQL”*, *„Active Directory”*), co doprowadzi do odrzucenia całego wymagania przez filtr anty-halucynacyjny (`waliduj_wymaganie()`), a w kolejnym sformułować je poprawnie (*„trwały magazyn danych”*), przez co przejdzie ono do końcowego JSON-a.

---

## 4. Wnioski dla Treningu Modelu (Dataset Pipeline)

Wdrożenie specyfikacji `opieka_v2.pdf` do datasetu treningowego i testowego znacząco zwiększy jego różnorodność:
* Dataset rozszerzy się o specjalistyczne słownictwo i logikę biznesową z obszaru księgowości, płac oraz analityki biznesowej (ERP), co jest kluczowe dla dostosowania modeli językowych (EuroLLM, PLLuM, Bielik) do szerszego spektrum systemów szpitalnych.
* Przetwarzanie powinno odbywać się z parametrem `--temperatura 0.0` w celu zapewnienia powtarzalności struktury testowej i stabilności audytu wymagań.
