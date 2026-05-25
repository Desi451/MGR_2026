# Skill: Analiza Pytań i Odpowiedzi (QA Dataset)

Niniejszy dokument definiuje standardy jakościowe, procedurę weryfikacji i twarde kryteria akceptacji dla syntetycznych zbiorów pytań i odpowiedzi (QA Dataset) przygotowywanych do fine-tuningu małych modeli językowych (7-11B parametrów) w środowisku RAG (Retrieval-Augmented Generation).

---

## 1. Cel i Kontekst Uczenia RAG

**Kluczowe założenie architektury:** W produkcyjnym systemie RAG bazą wiedzy wstrzykiwaną do kontekstu w czasie rzeczywistym będzie plik wymagań funkcjonalnych (np. [req_uokik.json](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_uokik.json)), a nie pary QA. 

Generowany zbiór pytań i odpowiedzi (QA Dataset) służy **wyłącznie do procesu fine-tuningu (dostrajania) małego modelu (7-11B)**. Uczy go on poprawnej i zwięzłej interpretacji wymagań funkcjonalnych, logicznego wnioskowania oraz precyzyjnego odpowiadania w oparciu o wstrzyknięty kontekst wymagań.

Zbiór ten kalibruje model w trzech kluczowych aspektach:
1. **Precyzyjnego Groundingu:** Wyciągania informacji i logicznego wnioskowania wyłącznie na podstawie dostarczonego w prompcie kontekstu wymagań funkcjonalnych, bez zmyślania faktów.
2. **Krótkiego i Bezpośredniego Stylu:** Eliminacji korporacyjnego lania wody i "slopu" na rzecz zwięzłych, technicznych odpowiedzi.
3. **Rejekcji Pytań Bez Pokrycia (Trening Negatywny):** Zdolności do precyzyjnego odpowiadania "brak danych" w przypadku pytań o nieobecne szczegóły techniczne lub implementacyjne, zamiast halucynowania.

---

## 2. Lokalizacja Danych w Nowym Potoku

W nowym potoku `x_Dastaset_pipeline` dane znajdują się w:
- **Wymagania wejściowe (JSON):** `d:\MGR_2026\x_Dastaset_pipeline\2.requirements\output\req_*.json`
- **Generowany zbiór QA (TXT / JSONL):** `d:\MGR_2026\x_Dastaset_pipeline\3.Qa\output\dataset_*.txt`

---

## 3. Twarde Kryteria Jakościowe Datasetu QA

Każdy wygenerowany plik zbiory QA musi spełniać poniższe **5 twardych kryteriów jakościowych**:

### K-01: Bezwzględna Agnostyczność Technologiczna (Grounding)
* **Zasada:** W pytaniach i odpowiedziach merytorycznych kategorycznie zabrania się używania pojęć technologicznych (np. *React, Angular, PostgreSQL, MySQL, JWT, LDAP, REST API, HTML, CSS*). 
* **Weryfikacja i Spójność:** Słownictwo użyte w parach QA (pytaniach i odpowiedziach) musi być **lustrzanym odbiciem oraz precyzyjnym logicznym rozwinięciem terminologii zastosowanej w plikach wymagań funkcjonalnych** (np. [req_uokik.json](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_uokik.json)). 
  * Jeśli w pliku JSON pojęcie techniczne zostało zmapowane na opisowe (np. *WYSIWYG* $\rightarrow$ *wizualny edytor treści*, *Google Analytics* $\rightarrow$ *zewnętrzne narzędzia do analizy ruchu*), to wygenerowane pary QA muszą bezwzględnie i konsekwentnie stosować te same zmapowane, czyste pojęcia funkcjonalne. Zabrania się wprowadzania innych pojęć technologicznych lub ponownego używania skrótów technicznych z dokumentu źródłowego.

### K-02: Brak Zwrotów Wprowadzających (Anti-Slop)
* **Zasada:** Odpowiedzi nie mogą zawierać stylistycznego balastu ani wstępów-zapychaczy. Odpowiedź musi zaczynać się bezpośrednio od merytorycznego faktu.
* **Zakazane frazy na początku odpowiedzi:**
  * ❌ *„Na podstawie dostarczonego fragmentu...”*
  * ❌ *„Zgodnie z kryteriami...”*
  * ❌ *„Jak wskazuje kontekst...”*
  * ❌ *„W oparciu o wymaganie...”*
  * ❌ *„Warto zauważyć, że...”*
* **Przykład:**
  * ❌ *Źle:* „Zgodnie z podanym kontekstem, administrator ma możliwość zablokowania konta użytkownika.”
  *  *Dobrze:* „Administrator ma możliwość zablokowania konta użytkownika.”

### K-03: Trening Negatywny / Rejekcja (Negative Constraint)
* **Zasada:** Aby model nie halucynował przy braku danych, zbiór QA musi zawierać pytania o nieobecne w kontekście szczegóły techniczne (np. konkretne technologie, bazy danych, frameworki, protokoły czy standardy). 
* **Oczekiwana Odpowiedź:** Na takie pytania odpowiedź musi brzmieć jednoznacznie:
  > *"Dostarczone wymagania funkcjonalne nie precyzują tych informacji."* lub *"Dostarczony dokument nie zawiera szczegółów technicznych ani implementacyjnych na ten temat."*
* **Wskaźnik:** Zaleca się, aby około 20-30% pytań w całym zbiorze stanowiły pytania o rejekcję w celu skutecznej kalibracji modelu w RAG.

### K-04: Zwięzłość i Długość (Brevity Constraint)
* **Zasada:** Odpowiedzi referencyjne muszą być krótkie, precyzyjne i mierzalne.
* **Rozmiar:** Maksymalnie **1-3 zdania** oraz **do 50 słów**. Eliminujemy dygresje i rozważania teoretyczne.

### K-05: Zgodność z Konwencją Inżynierii Oprogramowania i Wymagań
* **Zasada:** Pytania i odpowiedzi nie mogą być powierzchowne (np. *"O czym jest to wymaganie?"*). Muszą precyzyjnie odzwierciedlać esencję inżynierii oprogramowania i dotykać konkretnych aspektów funkcjonalnych systemu:
  1. **Reguły biznesowe (Business Rules):** Warunki konieczne do wykonania akcji, stany przejściowe obiektów, spójność logiczna danych.
  2. **Role i Autoryzacja (RBAC):** Kto dokładnie wykonuje akcję, jakie uprawnienia są wymagane do odczytu/zapisu.
  3. **Obsługa błędów i wyjątków (Exception/Alternative Flows):** Reakcja systemu na niepoprawne dane, nieudane uwierzytelnienie, naruszenie reguł biznesowych.
  4. **Warunki brzegowe (Edge Cases):** Zachowanie systemu w sytuacjach skrajnych (np. limity czasu, liczby rekordów, brak powiązanych danych).
* **Styl pytań:** Pytania powinny używać precyzyjnego słownictwa domenowego (np. *„W jaki sposób system waliduje...”*, *„Jakie warunki muszą być spełnione, aby...”*, *„Jak system reaguje, gdy redaktor...”*).

---

## 4. Procedura Analizy i Audytowania Zbioru QA

W celu zweryfikowania jakości zbioru należy przejść następujące kroki:

### Krok 1: Weryfikacja Spójności z Konwencją Inżynierii Oprogramowania
* Wybierz losowo 10 bloków QA.
* Zweryfikuj, czy pytania badają konkretne reguły biznesowe, walidację, uprawnienia ról lub obsługę wyjątków, a nie powierzchowne tematy.
* Upewnij się, że zbiór zawiera odpowiedni odsetek pytań negatywnych (rejekcji) do kalibracji.

### Krok 2: Audyt Czystości Technologicznej i Slopu
* Uruchom skanowanie pliku pod kątem przecieków słów technicznych oraz zabronionych fraz-zapychaczy.
* Wyszukaj w pliku tekstowym wystąpienia zwrotów grzecznościowych ("Oczywiście", "Chętnie").

### Krok 3: Analiza Długości i Zwięzłości
* Zbadaj losową próbkę 10 odpowiedzi pod kątem długości (czy nie przekraczają 50 słów).
