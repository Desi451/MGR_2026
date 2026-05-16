# Plan: Budowa Optymalnego Zbioru Danych dla Fine-Tuningu RAG

## Tło i diagnoza

### Skąd pochodzą obecne zbiory?

Bazowe zbiory w `jsonl_with_context` mają **identyczną liczbę rekordów** – opieka i with_req po **3482**, rynek **/2454**, uokik **/1382**. Oznacza to, że `_rag` i `_with_req` to ta sama zawartość, różniąca się tylko formatowaniem promptu użytkownika (skrypt `optimize_rag.py` zredukował każdy do innej wielkości przez downsampling MAX_QA_PER_CONTEXT=4).

### Co zrobił `optimize_rag.py`?

| Operacja | Efekt | Problem |
|---|---|---|
| **Downsampling** do 4 QA/kontekst | Redukcja duplikatów kontekstu | Wyrzucono dużo dobrego materiału |
| **Detekcja halucynacji** (keyword overlap <20%) | Generowanie odmów | Heurystyka bardzo zgrubna – błędne FP/FN |
| **Czyszczenie slop** (7 prefixów) | Usuwanie "AI slopu" | Lista jest bardzo krótka i niereprezentatywna |
| **Dodanie system promptu** | Spójność formatu | OK |

### Co wiemy z wyników treningów i testów?

**Trening:**
- `opieka_new` (na `_rag_optimized`): final train loss **0.6669**, val loss **0.8381** — gap ~0.17 → lekki overfitting
- `rynek_new` (na `_rag_optimized`): final train loss **0.8047**, val loss **0.8810** — gap ~0.08 → OK, ale krótki trening (96 kroków vs 234 dla opieki)
- `opieka_stary eurollm` (na `_with_req` bez optymalizacji): val loss **0.9065** — gorzej

**Testy (similarity score):**
- `eurollm_new/opieka`: avg **0.9353** 
- `eurollm/opieka` (stary, bez optymizacji): avg **0.9382**

Modele generują odpowiedzi sensowne, ale **zbyt długie i zbyt generyczne** (dodają rekomendacje, technologie, RODO nawet gdy kontekst tego nie zawiera — halucynacje topikalne). Pytania typy "Jakie potencjalne problemy..." lub "Jakie technologie..." regularnie generują odpowiedzi wykraczające poza kontekst.

> [!IMPORTANT]
> **Kluczowe wnioski diagnostyczne:**
> 1. Brak odmów w bazowym zbiorze = model nie wie kiedy powiedzieć "nie wiem"
> 2. Odpowiedzi obecne w zbiorze są zbyt rozbudowane – uczą modelu gadatliwości
> 3. Downsampling do 4 QA/kontekst był za agresywny – wyrzucił dobre dane
> 4. Detekcja halucynacji keyword-based jest zawodna

---

## Cel

Zbudować jeden, maksymalnie duży i jakościowy zbiór danych na bazie `jsonl_with_context`, który:
1. **Uczy odmawiania** gdy kontekst nie zawiera odpowiedzi
2. **Uczy zwięzłości** — odpowiedzi ściśle z kontekstu, bez dygresji
3. **Nie usuwa za dużo** danych przez agresywny downsampling
4. **Jest spójny formatem** dla inferencji RAG

---

## Proponowane zmiany względem `optimize_rag.py`

### Zmiana 1: Wyższy MAX_QA_PER_CONTEXT (4 → 8 lub brak limitu)

Oryginalny limit 4 QA/kontekst wyrzucił ~70% danych z rynku i uokik. Zwiększamy do **8** lub całkowicie go usuwamy – duplikaty kontekstu przy różnych pytaniach to **pożądana augmentacja**.

### Zmiana 2: Lepsza generacja odmów (3 metody łączone)

Zamiast tylko keyword overlap:
```
Metoda A (keyword overlap) – zostawiamy jako bazę (próg 0.15 zamiast 0.20)
Metoda B (długość odpowiedzi) – krótkie odpowiedzi < 30 słów + brak kluczowych słów z pytania → odmowa
Metoda C (syntaktyczna) – pytanie zawiera "potencjalne problemy", "technologie", "narzędzia" 
                          bez odpowiednika w kontekście → odmowa (te pytania często halucynują)
```

Cel: **20–30% odmów** w zbiorze końcowym.

### Zmiana 3: Agresywniejsze czyszczenie odpowiedzi (slop + długość)

- Rozszerzona lista slop prefixów (z analizy odpowiedzi modelu)
- **Truncacja** długich odpowiedzi: jeśli odpowiedź > 150 słów i ma więcej niż 2 zdania niezakorzenione w kontekście → przycinamy do pierwszych 2-3 zdań
- Usuwanie odpowiedzi kończących się na "Warto rozważyć...", "Istotne jest również..." bez konkretnych danych z kontekstu

### Zmiana 4: Fuzzy deduplication zamiast exact context match

Obecny downsampling używa exact match klucza kontekstu. Zamiast tego: **MinHash LSH** lub prostszy **Jaccard similarity > 0.85** → grupuj razem, weź max 6 QA z grupy.

### Zmiana 5: Buduj jeden zbiór łączony (opieka + rynek + uokik)

Połączymy wszystkie domeny w jeden trening (multi-domain fine-tuning) z zachowaniem proporcji domen.

---

## Proponowana architektura nowego skryptu

```
DatasetAnalysis/
├── 01_analyze_base.py          # Analiza i statystyki bazowych zbiorów
├── 02_build_optimized_v2.py    # Nowy skrypt optymalizacji
├── 03_validate_dataset.py      # Weryfikacja zbioru końcowego
├── datasets/
│   ├── combined_train.jsonl    # Połączony pełny zbiór
│   ├── combined_train_rag.jsonl
│   └── stats_report.json       # Raport statystyk
└── reports/
    └── analysis_report.md
```

---

## Plan realizacji krok po kroku

### Krok 1: Analiza bazowych zbiorów `01_analyze_base.py`
- Policz rekordy per domena
- Sprawdź dystrybucję długości odpowiedzi (słowa)
- Znajdź najbardziej typowe "slop" frazy w odpowiedziach
- Sprawdź ile kontekstów jest zduplikowanych dokładnie vs semantycznie
- Sprawdź current odmów (powinno być 0 w bazowych)

### Krok 2: Budowa zbioru `02_build_optimized_v2.py`
Parametry do konfiguracji:
```python
MAX_QA_PER_CONTEXT_GROUP = 8       # uprzednio 4
MISMATCH_THRESHOLD = 0.15          # uprzednio 0.20
TARGET_NEGATIVE_RATIO = 0.25       # 25% odmów
MAX_ANSWER_WORDS = 120             # truncacja długich odpowiedzi
JACCARD_SIM_THRESHOLD = 0.85       # fuzzy dedup
```

### Krok 3: Walidacja `03_validate_dataset.py`
- Verify stosunek odmów
- Verify format wszystkich rekordów
- Verify brak pustych pól
- Wypisz przykłady z każdej kategorii
- Generuj raport końcowy

### Krok 4: Raport porównawczy
Porównanie: stary vs nowy zbiór (liczba rekordów, % odmów, avg długość odpowiedzi)

---

## Oczekiwane rozmiary zbiorów końcowych

| Domena | Baza (#) | Stary optimized (#) | Nowy optimized (szac.) |
|---|---|---|---|
| opieka | 3482 | 2774 (-20%) | ~3200 (-8%) |
| rynek | 2454 | 1113 (-55%) | ~2100 (-14%) |
| uokik | 1382 | 1123 (-19%) | ~1200 (-13%) |
| **łącznie** | **7318** | **5010** | **~6500** |

Szacowany % odmów: ~25% = ~1600 przykładów negatywnych

---

## Plan weryfikacji

### Po budowie datasetu:
1. Uruchom `03_validate_dataset.py` → metrics OK
2. Sprawdź 20 losowych rekordów manualnie

### Po fine-tuningu (kolejny etap):
1. Porównaj val_loss z poprzednim treningiem (cel: ≤ 0.83)
2. Uruchom test RAG na 100 pytaniach
3. Sprawdź czy model poprawnie odmawia dla pytań bez pokrycia w kontekście

> [!WARNING]
> **Zbiory z `jsonl_optimized` traktujemy jako zbędne** – nie będziemy ich używać ani modyfikować. Cały pipeline zaczyna od `jsonl_with_context`.
