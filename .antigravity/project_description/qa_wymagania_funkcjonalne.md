# Generowanie Par QA z Wymagań Funkcjonalnych

Dokument opiera się na kodzie i logice zaimplementowanej w etapie [3.Qa](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa). Opisuje on rolę, strukturę oraz szczegółowe, sztywne zasady generowania i walidacji par Pytanie-Odpowiedź (QA) na podstawie wymagań funkcjonalnych systemu.

---

## 1. Czym jest Zbiór Par QA z Wymagań Funkcjonalnych?

Zbiór par QA z wymagań funkcjonalnych to zestaw ustrukturyzowanych danych uczących i ewaluacyjnych przygotowywanych na potrzeby dostrajania instrukcyjnego (**Instruction Tuning / QLoRA**) modeli językowych o parametrach 8-11B (np. *EuroLLM-9B*, *Llama-PLLuM-8B*, *Bielik-11B*).

### Cel i Rola w Architekturze RAG
Modele te będą działały w architekturze **RAG (Retrieval-Augmented Generation)**. Oznacza to, że podczas działania systemu produkcyjnego, fragmenty wymagań funkcjonalnych będą wstrzykiwane bezpośrednio do okna kontekstowego modelu jako baza wiedzy. Zadaniem modelu jest precyzyjne wnioskowanie wyłącznie w oparciu o ten kontekst.

Aby model nauczył się poprawnie wykonywać to zadanie, zbiór treningowy musi go uczyć:
1. **Rygorystycznego wnioskowania** z kontekstu technicznego (dla pytań merytorycznych).
2. **Rezygnacji z odpowiedzi (rejekcji)** przy braku odpowiednich informacji w kontekście (dla pytań o szczegóły implementacyjne).

### Struktura Bloku Danych wejściowych i Wyjściowych
Każda próbka generowana jest na podstawie atomowego fragmentu wymagań przygotowanych w kroku [2.requirements](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements). Fragment ten powstaje poprzez połączenie **jednej historyjki użytkownika (User Story)** z **jednym, konkretnym kryterium akceptacji (Acceptance Criterion)** w formacie `Given-When-Then`.

Pary QA są składowane w plikach tekstowych (np. [dataset_uokik.txt](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/output/dataset_uokik.txt)) o następującym formacie:

```text
Na podstawie poniższego kontekstu, odpowiedz na pytanie.

Kontekst:
Historyjka użytkownika: [Treść historyjki]
Kryterium akceptacji: [Jedno wybrane kryterium akceptacji]

Pytanie: [Sformułowane pytanie]

Odpowiedź: [Bezpośrednia, zwięzła odpowiedź]

---
```

---

## 2. Jak Powinny Powstawać Pary QA? (Sztywne Definicje i Reguły)

Proces generowania, realizowany przez skrypt [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py), podlega rygorystycznym ograniczeniom. Standard jakości jest definiowany przez funkcję [stworz_prompt_generujacy](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L140).

### A. Pary Merytoryczne (Precyzja Inżynieryjna)
Pary te testują wiedzę zawartą bezpośrednio w kryteriach akceptacji i badają: reguły biznesowe, walidację danych, autoryzację ról i obsługę wyjątków.

> [!IMPORTANT]
> **Sztywne Szablony Pytań (Obowiązkowe):**
> Każde wygenerowane pytanie merytoryczne **musi** pasować do jednego z poniższych szablonów:
> - *„Jak system reaguje, gdy [akcja z kryterium]?”*
> - *„Co jest warunkiem koniecznym do [rezultat z kryterium]?”*
> - *„W jaki sposób system weryfikuje [walidacja z kryterium]?”*
> - *„Kto jest uprawniony do [akcja z kryterium]?”*
> - *„Jaki jest oczekiwany rezultat, gdy [warunek z kryterium]?”*
> - *„Co się stanie, jeśli [warunek brzegowy / błąd z kryterium]?”*

> [!WARNING]
> **Zakazane Szablony Pytań (Niedozwolone):**
> Kategorycznie zabrania się używania ogólnych i powierzchownych pytań prowadzących do odpowiedzi-sloganów:
> - *„Jakie są cele / główne cele...”*
> - *„Jakie działania może wykonywać...”*
> - *„O czym jest to wymaganie / historyjka...”*
> - *„Jakie elementy powinny zapewnić wysoką jakość...”*
> - *„Jakie są główne założenia / zasady...”*

### B. Spójność Pojęciowa i Grounding
- **Zakaz halucynacji:** Odpowiedzi muszą bezpośrednio opierać się na podanym tekście. Zabrania się wymyślania zachowań systemu, limitów czy alternatywnych ścieżek, jeśli nie zostały ujęte w kryteriach.
- **Zgodność terminologiczna:** Należy stosować wyłącznie pojęcia obecne w wymaganiach funkcjonalnych. Jeśli w tekście zamiast zwrotu technicznego (np. *WYSIWYG*) użyto pojęcia biznesowego (np. *wizualny edytor treści*), model w parze QA musi bezwzględnie użyć pojęcia biznesowego.

---

## 3. Trening Rejekcyjny / Negatywny (Obsługa Braku Danych)

Aby zapobiec halucynacjom modeli w architekturze RAG, dataset musi nauczyć model poprawnego odmawiania odpowiedzi w przypadku, gdy kontekst nie zawiera żądanych informacji.

- **Proporcja:** Na każdy analizowany fragment wymagań generowana jest **dokładnie 1 para rejekcyjna** (umieszczana jako ostatnia w bloku).
- **Tematyka:** Pytania te dotyczą szczegółów implementacyjnych, infrastrukturalnych lub technologicznych, które z natury nie powinny znajdować się w wymaganiach funkcjonalnych (np. bazy danych, frameworki backendowe/frontendowe, szczegółowe biblioteki, specyficzne protokoły).
  * *Przykład:* „W jakim języku programowania napisać ten moduł?”, „Jaki system bazodanowy przechowuje te dane?”.
- **Sztywne Formuły Odmowy (Dozwolone są wyłącznie poniższe odpowiedzi):**
  1. *"Dostarczone wymagania funkcjonalne nie precyzują tych informacji."*
  2. *"Dostarczony dokument nie zawiera szczegółów technicznych ani implementacyjnych na ten temat."*

> [!CAUTION]
> **Krytyczna Weryfikacja Fałszywych Negatywów:**
> Przed wygenerowaniem pary rejekcyjnej, system weryfikuje, czy odpowiedź na planowane pytanie nie znajduje się przypadkiem w analizowanym fragmencie (nawet pośrednio lub w postaci synonimu). Jeżeli jakikolwiek element kontekstu odpowiada na to pytanie, generowanie go jako pytania rejekcyjnego jest zabronione.

---

## 4. Zasada "Anti-Slop" i Zwięzłość

Odpowiedzi w zbiorze danych muszą być wolne od tzw. "slopu" – lania wody i zbędnych zwrotów grzecznościowych typowych dla modeli LLM.

- **Limit długości:** Odpowiedź merytoryczna musi być. Docelowo odpowiedź nie powinna przekraczać 50 słów, ale najważniejsze jest to aby nie było w niej żadnego slopu oraz zbędnych informacji. Odpowiedź powinna być maksymalnie zwięzła i konkretna, unikaj kwiecistych sformułowań.  
- **Brak wstępów:** Odpowiedź musi zaczynać się bezpośrednio od merytorycznego faktu. Niedozwolone są wstępy takie jak: *„Na podstawie dostarczonego fragmentu...”*, *„Zgodnie z wymaganiem...”*, *„Jak wskazuje kontekst...”*.
- **Programowa eliminacja slopu:** W funkcji [oczysc_i_waliduj_odpowiedz](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L314) zdefiniowano wyrażenia regularne usuwające automatycznie takie zwroty wprowadzające, dbając jednocześnie o zachowanie poprawnej wielkości pierwszej litery po modyfikacji.

---

## 5. Automatyczna Kontrola Jakości (Filtry Programowe)

W skrypcie [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) zaimplementowano filtry walidujące w funkcji [oczysc_i_waliduj_odpowiedz](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L314). Powodują one odrzucenie pary QA, jeśli:

| Nazwa Filtru | Reguła Walidacji | Powód Odrzucenia |
| :--- | :--- | :--- |
| **Filtr Długości** | Liczba słów w odpowiedzi < 2 | Zbyt krótka, pozbawiona sensu odpowiedź |
| **Filtr Wycieku Parsera** | Odpowiedź zawiera słowo "Pytanie:" lub "Odpowiedź:" | Błąd podziału bloków przez model generujący (LLM) |
| **Filtr Pytania w Odpowiedzi** | Odpowiedź merytoryczna (nie-rejekcyjna) zawiera `?` lub zaczyna się od zaimka pytającego (np. *czy*, *jak*, *dlaczego*) | Odpowiedź nie może być sformułowana jako pytanie |
| **Filtr Słów Zakazanych** | W parze merytorycznej pojawia się jedno ze słów: *React, Angular, Vue, HTML, CSS, Postgres, MySQL, Redis, MongoDB, JWT, LDAP, REST API, Webhook, Active Directory* | Wprowadzanie szczegółów implementacyjnych do pytań merytorycznych |

---

## 6. Proces Deduplikacji (Indeks Jaccarda)

Aby zapobiec zjawisku wycieku danych (data leakage) oraz powtarzaniu tych samych pytań w zbiorze treningowym, po generacji uruchamiany jest skrypt [delete_duplitactes.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py).

### Algorytm Deduplikacji ([deduplikuj_bloki](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L87)):
1. Każda para QA jest dzielona na blok. Wyodrębniany jest z niego sam tekst pytania za pomocą funkcji [wyodrebnij_pytanie](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L65).
2. Tekst pytania jest normalizowany w funkcji [normalizuj](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L73) (zamiana na małe litery, usunięcie znaków interpunkcyjnych, podział na słowa i zamiana w unikalny zbiór słów/tokenów).
3. Dla każdego nowego pytania wyliczane jest podobieństwo do pytań już zaakceptowanych za pomocą miary **Jaccarda** w funkcji [jaccard](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L80):
   $$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
4. **Próg podziału (Threshold):** Przyjęto próg podobieństwa **`PROG_JACCARD = 0.75`**.
5. Jeśli podobieństwo $J(A, B) \ge 0.75$, pytanie uznawane jest za duplikat semantyczny, a cała para QA zostaje bezpowrotnie usunięta ze zbioru danych.
