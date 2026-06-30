# 04 — Alternatywne rozwiązania i kierunki rozwoju

> Framing akademicki — propozycje usprawnień i kierunki dalszych badań (rozdział "Wnioski").
> To NIE są poprawki błędów (te w `05_niezbedne_poprawki.md`), lecz alternatywy projektowe.

## A. Metodologia ewaluacji RAG

### A1. Ujednolicony protokół retrievalu dla wszystkich modeli
Zamiast Bielik/EuroLLM (hybryda, k=1) vs PLLuM (FAISS, k=5) — wspólny retriever i wspólne k.
Pozwala to na **uczciwe porównanie cross-model** (model jako jedyna zmienna). Alternatywnie:
przeprowadzić *ablację* — raportować każdy model przy k ∈ {1, 3, 5} i przy retrieverze
dense-only vs hybrid, co da bogatszy materiał badawczy do pracy.

### A2. Metryki retrievalu oparte na identyfikatorach chunków
Zamiast dopasowania prefiksu 120 znaków — przypisać każdemu chunkowi stałe `chunk_id` i liczyć
**Recall@k, MRR, nDCG@k** na poziomie ID. Eliminuje to fałszywe "miss" dla parafraz i
uniezależnia metrykę od strategii chunkingu. To standard w literaturze IR — wzmacnia rygor pracy.

### A3. Ewaluacja end-to-end vs komponentowa
Rozdzielić raportowanie na: (1) jakość retrievalu, (2) jakość generacji przy *złotym* kontekście,
(3) jakość end-to-end. Pozwala jednoznacznie wskazać wąskie gardło każdego modelu.

## B. Architektura RAG i danych

### B1. Centralizacja retrievera w jednym module
`rag_common.py` już istnieje jako rdzeń — rozszerzyć go o jedyną implementację BM25/RRF/reranking
i importować wszędzie (testy, diagnostyka). Usuwa duplikację (zob. `03_slabe_strony.md` pkt 2).

### B2. Chunking semantyczny zamiast proporcjonalnego
`PDF_to_txt.py` dzieli tekst na ~3 części/stronę na granicach zdań (podział proporcjonalny).
Alternatywa: chunking semantyczny (po nagłówkach/sekcjach OPZ, albo embedding-based) — chunki
lepiej odpowiadałyby pojedynczym wymaganiom, poprawiając grounding i Precision@k.

### B3. Indeks ANN zamiast FAISS Flat
`IndexFlatIP` to wyszukiwanie wyczerpujące (dokładne, ale wolne przy skali). Przy małych
zbiorach domenowych jest OK; jako kierunek skalowania — `IndexHNSWFlat` / `IndexIVFFlat`.

## C. Generacja datasetu

### C1. Silniejszy lub zróżnicowany model-nauczyciel
Generacja korzysta z `gpt-4o-mini`. Alternatywa: model wyższej klasy do *weryfikacji krzyżowej*
par QA (drugi model jako sędzia faktów przed włączeniem do zbioru) — wyższa jakość gold standard.

### C2. Human-in-the-loop na próbce
Ręczna walidacja losowej próbki (np. 5-10%) par QA z raportem zgodności (inter-annotator
agreement). Dodaje to pracy *walidację ludzką* — mocny argument przeciw zarzutowi "dane czysto
syntetyczne, niezweryfikowane".

### C3. Konfiguracja deduplikacji semantycznej
Obecny dedup Jaccard (na słowach) łapie powtórzenia leksykalne. Alternatywa/uzupełnienie:
dedup po embeddingach (cosinus na e5) — wychwytuje parafrazy o różnym słownictwie.

## D. Inżynieria i reprodukowalność

### D1. Ścieżki względne + plik konfiguracyjny
Zastąpić twarde `d:/MGR_2026/...` ścieżkami względnymi (`Path(__file__).parent`) i centralnym
`config.yaml`/zmiennymi środowiskowymi. Umożliwia uruchomienie na dowolnej maszynie/Linux —
kluczowe dla reprodukowalności wyników przez recenzenta.

### D2. Parametryzacja domen zamiast osobnych skryptów
Uogólnić wzór EuroLLM (`finetune.py --domain`) na Bielik i PLLuM — jeden skrypt na model
zamiast trzech. Redukuje 6 plików do 2 i eliminuje rozjazdy między domenami.

### D3. Jeden kompletny manifest zależności + lock
Scalić zależności w jeden `requirements.txt` (lub `pyproject.toml`) z przypiętymi wersjami.
Determinizm środowiska = powtarzalność eksperymentu.

### D4. Cache/batchowanie wywołań modeli ewaluacyjnych
Batchowe `encode()` dla similarity oraz cache odpowiedzi LLM-judge (hash wejścia → wynik).
Niższy koszt API i większy determinizm liczb w pracy.

---

### Mapa priorytetów (wkład vs koszt)

| Propozycja | Wpływ na pracę mgr | Koszt wdrożenia |
|---|---|---|
| A1 ujednolicony protokół RAG | **wysoki** (porównywalność) | średni |
| A2 metryki po `chunk_id` | **wysoki** (rygor IR) | średni |
| C2 walidacja ludzka próbki | **wysoki** (wiarygodność danych) | niski-średni |
| D1 ścieżki względne / config | wysoki (reprodukowalność) | niski |
| B2 chunking semantyczny | średni | średni |
| B1 centralizacja BM25 | średni (jakość kodu) | niski |
| D2 parametryzacja domen | średni (utrzymanie) | niski |

> Rekomendacja na obronę: w rozdziale "Ograniczenia i dalsze prace" wymienić przede wszystkim
> A1, A2 i C2 — to one najmocniej odpowiadają na potencjalne zarzuty komisji.
