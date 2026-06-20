# Analiza wyników dostrajania modeli LLM — wnioski

## 1. Podsumowanie danych

### 1.1 Wyniki treningowe (v5)

| Model | Domena | Końcowy Train Loss | Końcowy Eval Loss | Δ (gap) | Czas [s] |
|---|---|---|---|---|---|
| Bielik-11B | UOKIK | 0.2104 | 0.2206 | **0.0102** | 6 841 |
| PLLuM-8B | UOKIK | 0.1998 | 0.2973 | **0.0975** | 4 647 |
| PLLuM-8B | RYNEK | 0.1685 | 0.2726 | **0.1041** | 12 058 |
| PLLuM-8B | OPIEKA | 0.1689 | 0.2929 | **0.1240** | 20 651 |
| EuroLLM-9B | UOKIK | 0.3624 | 0.4420 | **0.0796** | 6 871 |
| EuroLLM-9B | RYNEK | 0.2956 | 0.3999 | **0.1043** | 30 897 |

### 1.2 Wyniki testów RAG

| Model | Domena | RAG Precision@5 | Avg Cosine Similarity | Trafienia (z 100) |
|---|---|---|---|---|
| Bielik-11B (v4) | UOKIK | **0.93** | 0.9522 | 93 |
| PLLuM-8B (v5) | UOKIK | 0.91 | **0.9630** | 91 |
| PLLuM-8B (v5) | RYNEK | 0.82 | 0.9587 | 82 |
| PLLuM-8B (v5) | OPIEKA | 0.87 | 0.9549 | 87 |

> **Uwaga**: Brak testów RAG dla EuroLLM-9B oraz Bielik-11B v5.

---

## 2. Ocena poprawności treningu

### 2.1 Czy trening przebiegł prawidłowo?

**Częściowo tak** — nie wystąpiły błędy krytyczne (np. eksplozja gradientu, NaN loss), a modele wyraźnie się uczą (strata treningowa konsekwentnie spada). Jednak identyfikujemy istotne problemy:

#### ✅ Poprawne aspekty
- Krzywe strat treningowych mają prawidłowy, malejący kształt we wszystkich konfiguracjach.
- Bielik-11B wykazuje **minimalny gap** między train a eval loss (Δ = 0.01), co świadczy o dobrej generalizacji.
- Hiperparametry LoRA (dropout=0.05, weight_decay=0.05) są zgodne z dobrymi praktykami.
- Użycie warmup_ratio=0.1 zapobiega niestabilności na początku treningu.

#### ⚠️ Problemy wymagające uwagi

**Problem 1: Overfitting PLLuM-8B**

PLLuM-8B wykazuje **systematyczny overfitting** we wszystkich domenach. Gap train↔eval rośnie w drugiej połowie treningu:

- UOKIK: eval stagnuje na ~0.297 od 50% postępu, podczas gdy train spada do 0.199
- RYNEK: eval rośnie z 0.259 (70%) → 0.273 (100%) — **klasyczny wzorzec przeuczenia**
- OPIEKA: eval rośnie z 0.279 (70%) → 0.293 (90%) — **najgorszy przypadek**

Wniosek: 3 epoki to za dużo dla PLLuM na tych zbiorach danych. Model zaczyna się przeuczać po ok. 60-70% treningu.

**Problem 2: Wysokie straty EuroLLM-9B**

EuroLLM-9B osiąga straty **~2x wyższe** niż Bielik i PLLuM (eval loss 0.44 vs 0.22-0.30). Przyczyny:
- Model EuroLLM jest **mniej zaadaptowany do polszczyzny** niż Bielik/PLLuM, które są natywnie polskie — stąd wyższy punkt startowy i wolniejsza konwergencja.
- Mimo identycznych hiperparametrów (lr=5e-05, LoRA 32/64) EuroLLM wymaga innej konfiguracji.

> *Uwaga*: Flaga `Używanie system prompt: NIE` w logu treningu nie oznacza braku system promptu — dataset zawiera system prompt w każdym przykładzie. Skrypt po prostu nie dodaje dodatkowej warstwy promptu.

**Problem 3: Nierówna ewaluacja walidacyjna**

W kilku treningach (Bielik v5, EuroLLM uokik) ewaluacja walidacyjna wykonywana jest rzadko — wartość `N/A` pojawia się w pierwszych 20-50% treningu. Oznacza to, że `eval_steps` jest zbyt duże, co utrudnia wykrywanie momentu overfittingu.

---

## 3. Mocne strony

### 3.1 Bielik-11B — najlepsza generalizacja
- Najniższy gap train↔eval (0.01) spośród wszystkich modeli.
- Najwyższa RAG Precision@5 (0.93) nawet w wersji v4.
- Stabilna krzywa eval loss — brak oznak przeuczenia.

### 3.2 Wysoka trafność wyszukiwania RAG
- Precision@5 ≥ 0.82 we wszystkich testowanych konfiguracjach.
- Domena UOKIK osiąga najwyższe wyniki (0.91–0.93), co wskazuje na dobrą jakość indeksu FAISS i spójność danych źródłowych.

### 3.3 Wysokie similarity score
- Wszystkie modele generują odpowiedzi o cosine similarity > 0.95 względem referencyjnych.
- Oznacza to, że fine-tuned modele potrafią parafrazować informacje z kontekstu RAG w sposób semantycznie poprawny.

### 3.4 Poprawa v4 → v5
- Zwiększenie `max_seq_len` z 512 → 1024 i zmiana LoRA r=16→32 w PLLuM zmniejszyły overfitting (v4 miał train loss 0.07 przy eval 0.21 — drastyczny gap).
- Learning rate obniżony z 1.5e-04 → 5e-05, co ustabilizowało trening.

---

## 4. Słabe strony

### 4.1 Overfitting PLLuM-8B
- Gap Δ > 0.09 we wszystkich domenach (v5).
- Krzywa eval loss rośnie w ostatnich 30% treningu (szczególnie OPIEKA i RYNEK).
- Model zapamiętuje treningowe przykłady zamiast uogólniać.

### 4.2 EuroLLM-9B — słaba adaptacja
- Dwukrotnie wyższe wartości loss niż konkurencja.
- Brak testów RAG uniemożliwia ocenę faktycznej jakości odpowiedzi.
- Brak system promptu to istotne pominięcie konfiguracyjne.

### 4.3 Niekompletne pokrycie testowe
- Brak testów RAG dla EuroLLM-9B (folder pusty).
- Bielik-11B ma test tylko dla v4, nie v5 — nie można ocenić efektu ulepszeń.
- Brak porównywalnych testów cross-model na tych samych danych.

### 4.4 Zróżnicowana jakość RAG per domena
- RYNEK (0.82) ma o 11pp niższą precision niż UOKIK (0.93).
- Może to wynikać z:
  - Większej złożoności i objętości danych RYNEK (duży dokument specyfikacji).
  - Zbyt dużych / zbyt małych chunków w FAISS.
  - Mniejszej separowalności semantycznej historyjek użytkownika w domenie RYNEK.

### 4.5 Ograniczona metryka jakości odpowiedzi
- Cosine similarity (E5) mierzy **podobieństwo semantyczne**, nie **poprawność merytoryczną**.
- Model odpowiadający „Dostarczone wymagania funkcjonalne nie precyzują tych informacji" uzyskuje similarity ~0.82, mimo że odpowiedź jest semantycznie różna od referencyjnej — ale i tak dostaje relatywnie wysoki score.

---

## 5. Konkretne propozycje poprawy

### 5.1 Trening — redukcja overfittingu PLLuM

| Propozycja | Oczekiwany efekt |
|---|---|
| **Zmniejszyć liczbę epok do 2** (zamiast 3) | Trening zatrzyma się przed momentem wzrostu eval loss (~70% obecnego treningu). |
| **Dodać early stopping** (patience=3, metric=eval_loss) | Automatycznie zatrzyma trening, gdy eval loss przestanie spadać. |
| **Zwiększyć dropout LoRA do 0.10** (z 0.05) | Silniejsza regularyzacja, utrudni zapamiętywanie. |
| **Zwiększyć weight_decay do 0.10** (z 0.05) | Dodatkowa regularyzacja L2. |
| **Zmniejszyć learning rate do 2e-05** (jak Bielik) | Wolniejszy, ale stabilniejszy trening — Bielik z lr=2e-05 nie wykazuje overfittingu. |

### 5.2 EuroLLM — poprawa adaptacji

| Propozycja | Oczekiwany efekt |
|---|---|
| **Obniżyć learning rate do 2e-05** | Delikatniejsze dostrajanie — EuroLLM ma inną architekturę tokenizera i gorszy punkt startowy dla polszczyzny. |
| **Zwiększyć LoRA rank do 64** (r=64, α=128) | Więcej parametrów trenowalnych może pomóc modelowi, który startuje z wyższym loss. |
| **Rozważyć 4-5 epok** | Przy niższym LR model potrzebuje więcej czasu na konwergencję. |

### 5.3 RAG — poprawa precision dla RYNEK i OPIEKA

| Propozycja | Oczekiwany efekt |
|---|---|
| **Dostroić rozmiar chunków** (eksperyment 256/512/1024 tokenów) | Znaleźć optymalny rozmiar dla specyfiki domeny RYNEK. |
| **Dodać overlap między chunkami** (np. 20%) | Kontekst nie jest tracony na granicach chunków. |
| **Testować reranker** (cross-encoder) na wyszukanych wynikach | Poprawa jakości top-1 chunka przekazywanego do modelu. |
| **Zwiększyć top_k do 3** (z 1) | Model dostaje więcej kontekstu — ale wymaga testów, czy nie pogarsza jakości. |

### 5.4 Ewaluacja — pełniejszy obraz

| Propozycja | Oczekiwany efekt |
|---|---|
| **Uruchomić testy RAG dla EuroLLM-9B** | Bez testów nie można porównać modeli. |
| **Uruchomić test RAG dla Bielik-11B v5** | Ocena efektu ulepszeń v4→v5. |
| **Dodać LLM-as-a-judge** (GPT-4 oceniający poprawność) | Metryka faktycznej poprawności odpowiedzi, nie tylko podobieństwa. |
| **Wyodrębnić metrykę „odmów odpowiedzi"** | Zliczanie ile razy model odpowiada wariantem „nie precyzują tych informacji" — osobno analizować trafność tych odmów. |
| **Zwiększyć zbiór testowy** (n > 100) lub cross-validation | Zwiększenie wiarygodności statystycznej wyników. |

---

## 6. Ranking modeli (stan obecny)

Na podstawie dostępnych danych, kolejność modeli od najlepszego:

1. **Bielik-11B** — najlepsza generalizacja (minimalny gap), najwyższy RAG precision, ale ma tylko 1 test (v4/uokik).
2. **PLLuM-8B** — dobra jakość odpowiedzi (najwyższy avg similarity), ale wyraźny overfitting we wszystkich domenach. Wymaga korekty hiperparametrów.
3. **EuroLLM-9B** — najsłabsze wyniki treningowe (słabsza adaptacja do polszczyzny), brak testów RAG. Wymaga zmian hiperparametrów.

> **Rekomendacja**: Priorytetem powinno być (a) uruchomienie brakujących testów RAG, (b) redukcja overfittingu PLLuM przez zmniejszenie epok/LR, (c) obniżenie LR i zwiększenie LoRA rank dla EuroLLM.
