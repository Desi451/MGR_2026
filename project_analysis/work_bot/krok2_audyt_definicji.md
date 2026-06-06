# Krok 2: Audyt Plików Definicji

Weryfikacja poprawności technicznej i merytorycznej zasad oraz numerów linii przytoczonych w [wymagania_funkcjonalne.md](file:///d:/MGR_2026/project_analysis/definitions/wymagania_funkcjonalne.md) i [qa_wymagania_funkcjonalne.md](file:///d:/MGR_2026/project_analysis/definitions/qa_wymagania_funkcjonalne.md) poprzez porównanie z kodem w [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py), [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py), [delete_duplitactes.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py) oraz [audit_requirements.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/audit_requirements.py).

---

## A. Audyt `wymagania_funkcjonalne.md`

### A.1 Referencje do Linii Kodu (Linki)

| Linia doc | Twierdzenie | Cel w kodzie | Rzeczywista linia | Werdykt |
|:--|:---|:---|:---|:---|
| 43 | [stworz_prompt_generujacy](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L157) | `generate_req.py` L157 | `def stworz_prompt_generujacy(fragment_tekstu):` — **L157** | ✅ OK |
| 97 | [waliduj_wymaganie](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L300) | `generate_req.py` L300 | `def waliduj_wymaganie(wymaganie):` — **L300** | ✅ OK |
| 100 | [audit_file](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/audit_requirements.py#L47) | `audit_requirements.py` L47 | `def audit_file(filepath):` — **L47** | ✅ OK |

### A.2 Merytoryczna Weryfikacja Sekcji

#### Sekcja 1: Czym jest Wymaganie Funkcjonalne
| Twierdzenie (doc L33-37) | Weryfikacja w kodzie | Werdykt |
|:---|:---|:---|
| Klucz `historia_uzytkownika` w JSON | `generate_req.py` L175, L484 — klucz obecny | ✅ OK |
| Klucz `kryteria_akceptacji` w JSON | `generate_req.py` L176, L486 — klucz obecny | ✅ OK |
| Klucz `kontekst_zrodlowy` (fragment ≤2000 znaków) | `generate_req.py` L487: `"kontekst_zrodlowy": fragment[:2000]` | ✅ OK |

> [!NOTE]
> Doc mówi, że rekord zawiera „następujące klucze: `historia_uzytkownika`, `kryteria_akceptacji`, `kontekst_zrodlowy`". Klucze w kodzie: `historia_uzytkownika`, `kryteria_akceptacji`, `kontekst_zrodlowy` (L484-487). **Pełna zgodność.**

#### Sekcja 2A: Format User Story
| Twierdzenie | Linia w prompcie | Werdykt |
|:---|:---|:---|
| Szablon: `Jako [rola], chcę [funkcjonalność], aby [wartość biznesowa].` | `generate_req.py` L180 | ✅ OK |

#### Sekcja 2B: Kryteria Akceptacji (BDD)
| Twierdzenie | Linia w prompcie | Werdykt |
|:---|:---|:---|
| Minimum 3 kryteria na historię | L185: „Minimum 3 rozbudowane kryteria na historię." | ✅ OK |
| Format: Mając / Gdy / Wtedy | L186 | ✅ OK |
| Wymóg formy osobowej czasowników | L169, L186: „musi zawierać czasownik w formie osobowej" | ✅ OK |
| Mierzalność i testowalność | L187-189 | ✅ OK |

> [!WARNING]
> **Drobna rozbieżność w walidacji kodu:** Dokumentacja mówi o „minimum 3 kryteriach", ale [waliduj_wymaganie](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L326) sprawdza jedynie `len(wymaganie["kryteria_akceptacji"]) < 1` (L326), nie `< 3`. Prompt instruuje model do generowania ≥3, ale kod walidacyjny akceptuje wymagania z nawet 1 kryterium.

#### Sekcja 2C: Zakaz Wymagań Niefunkcjonalnych
| Twierdzenie | Linia w prompcie | Werdykt |
|:---|:---|:---|
| Ignorowanie UTF-8, Unicode, TLS 1.3 | L195 | ✅ OK |
| Ignorowanie zapisów kontraktowych | L195 + anty-wzorzec L231-236 | ✅ OK |
| Ignorowanie sloganów i deklaracji | L195 + anty-wzorzec L245-250 | ✅ OK |
| Ignorowanie ocen estetycznych | anty-wzorzec L238-243 | ✅ OK |

#### Sekcja 3: Agnostyczność Technologiczna (Słownik Mapowań)
| Pojęcie techniczne (doc) | Mapowanie w dokumencie | Obecność w prompcie `generate_req.py` | Werdykt |
|:---|:---|:---|:---|
| HTML5 / CSS3 / JavaScript / React / SPA | *responsywny i dynamiczny interfejs użytkownika* | L200 | ✅ OK |
| Google Analytics / Search Console | *zewnętrzne narzędzia do analizy ruchu...* | L201 | ✅ OK |
| Tagi OpenGraph / Google Snippets | *metadane optymalizacyjne...* | L202 | ✅ OK |
| JWT / tokeny sesyjne | *bezpieczny token identyfikujący sesję użytkownika* | L203 | ✅ OK |
| Active Directory / LDAP | *centralny rejestr tożsamości i uprawnień* | L204 | ✅ OK |
| PostgreSQL / MySQL | *trwały, transakcyjny magazyn danych* | L205 | ✅ OK |
| REST API / Webhooki | *standardowy interfejs integracyjny...* | L206 | ✅ OK |
| PDF / XLS / CSV | *formaty dokumentów biurowych...* | L207 | ✅ OK |
| WYSIWYG | *wizualny edytor treści* | L208 | ✅ OK |
| Markup / CSS Validation | *narzędzia do automatycznej weryfikacji...* | L209 | ✅ OK |

#### Sekcja 4.1: Walidacja w locie (`waliduj_wymaganie`)
| Twierdzenie (doc L97) | Weryfikacja w kodzie | Werdykt |
|:---|:---|:---|
| Sprawdza strukturę JSON | L306-329 — sprawdza typ, klucze, listę | ✅ OK |
| Filtruje pod kątem `ZAKAZANE_TERMINY` | L331-343 — iteruje po `ZAKAZANE_TERMINY` | ✅ OK |
| Przykładowe terminy: *react, django, postgres, docker, rest api, jwt, html, css, wysiwyg* | Zweryfikowane w zbiorze `ZAKAZANE_TERMINY` (L36-64) — **wszystkie obecne** | ✅ OK |

#### Sekcja 4.2: Audyt (`audit_requirements.py`)
| Twierdzenie (doc L100-105) | Weryfikacja w kodzie | Werdykt |
|:---|:---|:---|
| Skanowanie tablicą `ZABRONIONE` | [audit_requirements.py L20-44](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/audit_requirements.py#L20-L44) — tablica regex | ✅ OK |
| Przykłady: jwt, oauth, react, html, css, postgres, rest api, webhook | Zweryfikowane — **wszystkie obecne** w tablicy `ZABRONIONE` | ✅ OK |
| Oblicza liczbę historyjek | L67: `total_stories = len(data)` | ✅ OK |
| Oblicza liczbę kryteriów | L68-74: sumuje `len(criteria)` | ✅ OK |
| Średnia kryteriów ≥ 3.0 | L93-98: oblicza i wyświetla z adnotacją `(zalecane: ≥ 3.0)` | ✅ OK |

---

### A.3 Podsumowanie Audytu `wymagania_funkcjonalne.md`

| Kategoria | Wynik |
|:---|:---|
| Linki i numery linii | ✅ **3/3 poprawnych** |
| Struktura JSON i klucze | ✅ **Pełna zgodność** |
| Słownik mapowań technologicznych | ✅ **10/10 zgodnych** |
| Zasady promptu | ✅ **Zgodne z kodem** |
| Filtry walidacyjne | ⚠️ **1 rozbieżność**: dok. mówi „minimum 3 kryteria", kod akceptuje ≥1 |

---

## B. Audyt `qa_wymagania_funkcjonalne.md`

### B.1 Referencje do Linii Kodu (Linki)

| Linia doc | Twierdzenie | Cel w kodzie | Rzeczywista linia | Werdykt |
|:--|:---|:---|:---|:---|
| 41 | [stworz_prompt_generujacy](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L140) | `gen_qa.py` L140 | `def stworz_prompt_generujacy(fragment_tekstu: str) -> str:` — **L140** | ✅ OK |
| 94 | [oczysc_i_waliduj_odpowiedz](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L314) | `gen_qa.py` L314 | `def oczysc_i_waliduj_odpowiedz(pytanie: str, odpowiedz: str) -> str:` — **L314** | ✅ OK |
| 100 | [oczysc_i_waliduj_odpowiedz](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L314) | `gen_qa.py` L314 | Powtórzenie — ta sama funkcja | ✅ OK |
| 115 | [deduplikuj_bloki](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L87) | `delete_duplitactes.py` L87 | `def deduplikuj_bloki(bloki, prog):` — **L87** | ✅ OK |
| 116 | [wyodrebnij_pytanie](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L65) | `delete_duplitactes.py` L65 | `def wyodrebnij_pytanie(blok):` — **L65** | ✅ OK |
| 117 | [normalizuj](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L73) | `delete_duplitactes.py` L73 | `def normalizuj(tekst):` — **L73** | ✅ OK |
| 118 | [jaccard](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L80) | `delete_duplitactes.py` L80 | `def jaccard(set_a, set_b):` — **L80** | ✅ OK |

### B.2 Merytoryczna Weryfikacja Sekcji

#### Sekcja 2: Sztywne Definicje i Reguły

**Obowiązkowe szablony pytań (doc L48-54):**
| Szablon w dokumentacji | Obecność w prompcie `gen_qa.py` | Werdykt |
|:---|:---|:---|
| „Jak system reaguje, gdy [...]?" | L166 | ✅ OK |
| „Co jest warunkiem koniecznym do [...]?" | L167 | ✅ OK |
| „W jaki sposób system weryfikuje [...]?" | L168 | ✅ OK |
| „Kto jest uprawniony do [...]?" | L169 | ✅ OK |
| „Jaki jest oczekiwany rezultat, gdy [...]?" | L170 | ✅ OK |
| „Co się stanie, jeśli [...]?" | L171 | ✅ OK |

**Zakazane szablony pytań (doc L57-63):**
| Szablon w dokumentacji | Obecność w prompcie `gen_qa.py` | Werdykt |
|:---|:---|:---|
| „Jakie są cele / główne cele..." | L173 | ✅ OK |
| „Jakie działania może wykonywać..." | L174 | ✅ OK |
| „O czym jest to wymaganie / historyjka..." | L175 | ✅ OK |
| „Jakie elementy powinny zapewnić wysoką jakość..." | L176 | ✅ OK |
| „Jakie są główne założenia / zasady..." | L177 | ✅ OK |

#### Sekcja 3: Trening Rejekcyjny

| Twierdzenie (doc) | Weryfikacja w kodzie | Werdykt |
|:---|:---|:---|
| Dokładnie 1 para rejekcyjna per fragment | `gen_qa.py` L207: „Dodaj dokładnie **1 pytanie rejekcyjne**" | ✅ OK |
| Dwie dozwolone formuły odmowy | L190: obie formuły obecne w prompcie | ✅ OK |
| Krytyczna weryfikacja fałszywych negatywów (doc L82-84) | L192-198: pełna instrukcja z przykładem błędu | ✅ OK |
| Tematyka: szczegóły implementacyjne | L188-189, L198: „konkretnej technologii/bazy danych/frameworka" | ✅ OK |

#### Sekcja 4: Anti-Slop i Zwięzłość

| Twierdzenie (doc) | Weryfikacja w kodzie | Werdykt |
|:---|:---|:---|
| Limit 50 słów | L201: „1-3 zdania, maksymalnie 50 słów" | ✅ OK |
| Brak wstępów | L202-203: jawny zakaz + lista przykładów | ✅ OK |
| Programowa eliminacja slopu (doc L94) | L353-381: 7 wzorców regex anti-slop | ✅ OK |
| Zachowanie wielkości pierwszej litery | L379-380: `odpowiedz_clean[0].upper()` | ✅ OK |

> [!WARNING]
> **Błąd gramatyczny w dokumencie (doc L92):** Zdanie „Odpowiedź merytoryczna musi być." jest **urwane/niekompletne**. Brakuje przymiotnika — prawdopodobnie powinno brzmieć: „Odpowiedź merytoryczna musi być **zwięzła**." lub „musi być **krótka i treściwa**."

#### Sekcja 5: Automatyczna Kontrola Jakości (Tabela Filtrów)

| Filtr (doc L102-108) | Reguła w dok. | Weryfikacja w kodzie `gen_qa.py` | Werdykt |
|:---|:---|:---|:---|
| **Filtr Długości** | `< 2` słowa → odrzucenie | L327: `len(odpowiedz_clean.split()) < 2` | ✅ OK |
| **Filtr Wycieku Parsera** | Odpowiedź zawiera `Pytanie:` **lub** `Odpowiedź:` | L334: sprawdza `pytanie:`, `pytanie `, `pytania` — **brak sprawdzenia `odpowiedź:`** | ❌ **ROZBIEŻNOŚĆ** |
| **Filtr Pytania w Odpowiedzi** | Zawiera `?` lub zaczyna się od zaimka pytającego | L341-351: sprawdza `?` (L343) i zaimki (L348-350) | ✅ OK |
| **Filtr Słów Zakazanych** | Lista: React, Angular, Vue, HTML, CSS, Postgres, MySQL, Redis, MongoDB, JWT, LDAP, REST API, Webhook, Active Directory | L384-387: zbiór `ZAKAZANE` — **wszystkie obecne** | ✅ OK |

> [!IMPORTANT]
> **Rozbieżność w Filtrze Wycieku Parsera:**
> Dokument twierdzi, że filtr sprawdza zarówno słowo **„Pytanie:"** jak i **„Odpowiedź:"** w odpowiedzi. Jednak kod w [gen_qa.py L334](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L334) sprawdza wyłącznie warianty słowa „pytanie" (`pytanie:`, `pytanie `, `pytania`). **Nie ma sprawdzenia „odpowiedź:" ani „odpowiedzi".** Dokumentacja opisuje zachowanie szersze niż faktycznie zaimplementowane.

> [!NOTE]
> **Asymetria zbiorów `ZAKAZANE`:** Zbiór `ZAKAZANE_TERMINY` w `generate_req.py` (L36-64) zawiera **~60 terminów** (włącznie z docker, kubernetes, python, java itp.), podczas gdy zbiór `ZAKAZANE` w `gen_qa.py` (L384-387) zawiera tylko **14 terminów**. Dokumentacja nie wspomina o tej asymetrii. Jest to prawdopodobnie zamierzone (w QA filtrujemy tylko najczęstsze wycieki), ale powinno być udokumentowane.

#### Sekcja 5 (nieudokumentowane): Anti-Slop Regex

> [!WARNING]
> **Brak dokumentacji filtra Anti-Slop jako osobnego wiersza w tabeli:** Dokumentacja w Sekcji 5 wymienia 4 filtry w tabeli, ale **pomija filtr regex anti-slop** (L353-381), który jest piątym, niezależnym filtrem programowym. Ten filtr aktywnie **modyfikuje** (nie odrzuca) odpowiedzi, usuwając 7 kategorii fraz wprowadzających. Powinien być udokumentowany jako osobna pozycja, np.:
>
> | **Filtr Anti-Slop (Regex)** | Odpowiedź zaczyna się od fraz: *Na podstawie...*, *Zgodnie z...*, *W oparciu o...*, *Jak wynika z...*, *Kontekst wskazuje, że...* | Fraza jest usuwana, a pierwsza litera następnego słowa zamieniana na wielką |

#### Sekcja 6: Deduplikacja (Indeks Jaccarda)

| Twierdzenie (doc L113-121) | Weryfikacja w kodzie `delete_duplitactes.py` | Werdykt |
|:---|:---|:---|
| Wyodrębnianie pytania z bloku | [wyodrebnij_pytanie L65](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L65): regex `Pytanie:\s*(.*?)(?:\n\n|\nOdpowied)` | ✅ OK |
| Normalizacja: lowercase, usunięcie interpunkcji, podział na słowa → zbiór | [normalizuj L73](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L73): `.lower()`, `re.sub(r'[^\w\s]', '', ...)`, `set(tekst.split())` | ✅ OK |
| Wzór Jaccarda: J(A,B) = |A∩B| / |A∪B| | [jaccard L80](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L80): `len(set_a & set_b) / len(set_a \| set_b)` | ✅ OK |
| Próg: `PROG_JACCARD = 0.75` | [L21](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L21): `PROG_JACCARD = 0.75` | ✅ OK |
| Jeśli J ≥ 0.75 → duplikat → usunięcie | [L108](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L108): `if jaccard(...) >= prog:` | ✅ OK |

---

### B.3 Podsumowanie Audytu `qa_wymagania_funkcjonalne.md`

| Kategoria | Wynik |
|:---|:---|
| Linki i numery linii | ✅ **7/7 poprawnych** |
| Szablony pytań (obowiązkowe + zakazane) | ✅ **11/11 zgodnych** |
| Trening rejekcyjny | ✅ **Pełna zgodność** |
| Deduplikacja Jaccarda | ✅ **Pełna zgodność** |
| Anti-Slop (prompt) | ✅ **Zgodny** |
| Tabela filtrów programowych | ⚠️ **1 rozbieżność** + **1 brak** |

---

## C. Zestawienie Wszystkich Wykrytych Problemów

| # | Plik | Lokalizacja | Typ | Opis Problemu | Priorytet |
|:--|:---|:---|:---|:---|:---|
| 1 | `qa_wymagania_funkcjonalne.md` | L92 | ❌ Błąd gramatyczny | Urwane zdanie: „Odpowiedź merytoryczna musi być." — brakuje przymiotnika | Wysoki |
| 2 | `qa_wymagania_funkcjonalne.md` | L105 | ❌ Rozbieżność kod-dok | Filtr Wycieku Parsera: dok. twierdzi sprawdzenie `Odpowiedź:`, kod sprawdza tylko `Pytanie:` | Średni |
| 3 | `qa_wymagania_funkcjonalne.md` | L102-108 | ⚠️ Brak dokumentacji | Brak wiersza w tabeli dla **Filtra Anti-Slop (Regex)** — piąty filtr programowy | Niski |
| 4 | `wymagania_funkcjonalne.md` | L52 / kod L326 | ⚠️ Rozbieżność dok-kod | Doc: „minimum 3 kryteria", kod: `len(...) < 1` (akceptuje ≥1) | Średni |
| 5 | `qa_wymagania_funkcjonalne.md` | — | ⚠️ Brak dokumentacji | Asymetria zbiorów `ZAKAZANE`: generate_req ma ~60 terminów, gen_qa ma 14 | Niski |
| 6 | `qa_wymagania_funkcjonalne.md` | L75 | ⚠️ Uprzywilejowanie | Doc mówi „dokładnie 1 para rejekcyjna" — ale **brak programowej walidacji** tej proporcji w kodzie | Niski |

---

## D. Proponowane Poprawki

### D.1 `qa_wymagania_funkcjonalne.md` — L92 (Urwane zdanie)
```diff
- - **Limit długości:** Odpowiedź merytoryczna musi być. Docelowo odpowiedź nie powinna przekraczać 50 słów,
+ - **Limit długości:** Odpowiedź merytoryczna musi być zwięzła. Docelowo odpowiedź nie powinna przekraczać 50 słów,
```

### D.2 `qa_wymagania_funkcjonalne.md` — L105 (Filtr Wycieku Parsera)
```diff
- | **Filtr Wycieku Parsera** | Odpowiedź zawiera słowo "Pytanie:" lub "Odpowiedź:" | Błąd podziału bloków przez model generujący (LLM) |
+ | **Filtr Wycieku Parsera** | Odpowiedź zawiera warianty słowa „pytanie" (`pytanie:`, `pytanie `, `pytania`) | Błąd podziału bloków przez model generujący (LLM) |
```

### D.3 `qa_wymagania_funkcjonalne.md` — nowy wiersz w tabeli filtrów (po L108)
```diff
+ | **Filtr Anti-Slop (Regex)** | Odpowiedź zaczyna się od fraz typu: *Na podstawie...*, *Zgodnie z...*, *W oparciu o...*, *Jak wynika z...*, *Kontekst wskazuje, że...* | Fraza jest automatycznie usuwana (nie odrzucana), pierwsza litera następnego wyrazu zamieniana na wielką |
```

### D.4 `wymagania_funkcjonalne.md` — L52 (lub zmiana kodu)
**Opcja A (poprawka dokumentacji):**
```diff
- Każda historia użytkownika musi być sformułowana [...] z **minimum 3 rozbudowanymi kryteriami akceptacji**
+ Każda historia użytkownika musi być sformułowana [...] z **co najmniej 1 kryterium akceptacji** (prompt instruuje model do generowania ≥3, ale walidator programowy akceptuje ≥1)
```
**Opcja B (poprawka kodu — zalecana):**
```diff
- if len(wymaganie["kryteria_akceptacji"]) < 1:
+ if len(wymaganie["kryteria_akceptacji"]) < 3:
```
