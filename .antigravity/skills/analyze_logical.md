# Skill: Logiczna i Strukturalna Analiza Wymagań i QA (Logical Domain Requirements Validation)

Niniejszy dokument opisuje umiejętność przeprowadzania logicznej, strukturalnej i domenowej walidacji wymagań funkcjonalnych oraz wygenerowanych na ich podstawie par QA. Weryfikacja ta gwarantuje optymalną zbieżność i poprawność wnioskowania małego modelu językowego ($\le$ 11B) w procesie fine-tuningu i produkcyjnym systemie RAG.

---

## 1. Cel i Uzasadnienie Eliminacji Kontekstu Źródłowego

**Bezwzględna zasada potoku:** Do generowania par QA oraz jako bazę wiedzy dla produkcyjnego RAG dostarcza się **wyłącznie oczyszczone, zmapowane wymagania funkcjonalne (historyjka użytkownika + kryteria akceptacji)** z pliku [req_uokik.json](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_uokik.json). 

**Dlaczego KATEGORYCZNIE eliminuje się surowy `kontekst_zrodlowy` (wycinki z PDF)?**
1. **Unikanie przecieków technologicznych:** Surowy kontekst źródłowy z OPZ PDF zawiera zabronione pojęcia (np. *Google Analytics, OpenGraph, WYSIWYG*). Wstrzyknięcie go do promptu generującego QA drastycznie zwiększa ryzyko wycieku tych pojęć do pytań i odpowiedzi.
2. **Spójność RAG vs Dataset Uczący:** W systemie produkcyjnym RAG model będzie miał w kontekście wyłącznie oczyszczony plik wymagań JSON. Jeśli zbiór QA (na którym model się uczy) powstanie przy użyciu szczegółów z surowego OPZ (których potem w RAG nie będzie), model nauczy się wnioskować na podstawie nieobecnych danych, co doprowadzi do halucynacji.
3. **Pojęciowa czystość:** Historyjka i kryteria akceptacji stanowią w pełni zmapowaną, agnostyczną całość. Ich połączenie to jedyne poprawne i stabilne źródło faktów dla modelu.

---

## 2. Filary Logicznej Analizy Wymagań i QA

Podczas logicznego audytu zbioru wymagań i QA należy weryfikować poprawność w oparciu o poniższe cztery filary inżynierii wymagań:

### Filar I: Spójność Ról i Aktorów (Actor consistency)
* **Zasada:** Aktorzy występujący w historiach użytkownika oraz kryteriach akceptacji (np. `Zamawiający`, `Wykonawca`, `redaktor`, `administrator systemu`) muszą być konsekwentnie używani w wygenerowanych pytaniach i odpowiedziach.
* **Błąd logiczny:** Pojawienie się w QA ról niezdefiniowanych w wymaganiach (np. „klient” zamiast „konsument”) lub przypisywanie akcji niewłaściwym rolom (np. dawanie redaktorowi uprawnień administratora serwera).

### Filar II: Logika Przepływu Stanów i Sterowania (State and Flow Logic)
* **Zasada:** Weryfikacja logicznej spójności relacji przyczynowo-skutkowych. 
* **Struktura logiczna:**
  * **Stan początkowy (Mając):** Musi logicznie umożliwiać wykonanie akcji.
  * **Wydarzenie/Akcja (Gdy):** Musi być bezpośrednim bodźcem wywołującym zmianę.
  * **Rezultat (Wtedy):** Musi być logiczną i bezpośrednią konsekwencją akcji.
* **Błąd logiczny:** Niejasne przejścia stanów (np. *„Mając zablokowane konto, Gdy zaloguję się...”* – sprzeczność logiczna, zablokowany użytkownik nie może się zalogować).

### Filar III: Spójność Logiczna Reguł Biznesowych i Walidacji
* **Zasada:** Weryfikacja poprawności ograniczeń i warunków brzegowych.
* **Błąd logiczny:** Generowanie pytań lub odpowiedzi sprzecznych z regułami biznesowymi zawartymi w kryteriach (np. wymaganie twierdzi, że etap I trwa maksymalnie 200 dni, a odpowiedź w QA podaje 12 miesięcy).

### Filar IV: Obsługa Wyjątków i Treningu Negatywnego
* **Zasada:** Pytania o technologie lub nieobecne funkcje muszą bezwzględnie kończyć się poprawnym obsłużeniem rejekcji (brak danych).
* **Błąd logiczny:** Próba "odgadnięcia" lub wydedukowania szczegółu technicznego przez model generujący QA, np. podanie konkretnego algorytmu szyfrowania lub bazy danych, o której wymaganie milczy.

---

## 3. Procedura Walidacji Logicznej

### Krok 1: Weryfikacja Wejścia (Requirements JSON)
* Sprawdź spójność i logiczną poprawność par `historia_uzytkownika` $\leftrightarrow$ `kryteria_akceptacji`.
* Upewnij się, że kryteria akceptacji bezpośrednio weryfikują cel biznesowy opisany w historii użytkownika.

### Krok 2: Weryfikacja Wyjścia (QA Dataset)
* Wybierz losową próbkę 5% par QA dla danej domeny.
* **Sprawdź Grounding:** Czy odpowiedź nie wprowadza założeń, funkcji lub bytów niewymienionych w wymaganiach?
* **Sprawdź Rejekcję:** Czy pytania negatywne otrzymały dokładnie zdefiniowaną, ujednoliconą odpowiedź o braku danych w specyfikacji funkcjonalnej?
* **Sprawdź Anti-Slop:** Czy każda odpowiedź przechodzi bezpośrednio do faktów bez wstępów-zapychaczy?
