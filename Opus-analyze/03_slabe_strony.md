# 03 — Słabe strony projektu

> Framing akademicki — ograniczenia metodologiczne i dług techniczny. Z odwołaniami do kodu.
> Usterki blokujące uruchomienie wyodrębniono w `05_niezbedne_poprawki.md`.

## 1. Niespójność protokołu ewaluacji RAG (ograniczenie metodologiczne)

Najważniejsza słabość z punktu widzenia obrony:

| | Bielik / EuroLLM | PLLuM |
|---|---|---|
| Retriever | hybryda (FAISS + BM25 + RRF) | tylko FAISS (dense) |
| Reranker | cross-encoder (top-1) | brak |
| TOP_K do LLM | 1 | 5 |
| Metryka | **Precision@1** | **Precision@5** |

**Problem:** modele są porównywane w **różnych warunkach retrievalu**. P@1 i P@5 to różne
metryki — wyższy wynik PLLuM może wynikać z większego okna (5 chunków), nie z lepszego modelu.
To **podważa porównywalność cross-model** i jest pierwszym pytaniem, jakie zada komisja.

**Rekomendacja:** ujednolicić retriever i TOP_K dla wszystkich modeli albo jawnie opisać to
jako celową zmienną eksperymentu i raportować metryki przy tym samym k.

## 2. Duplikacja implementacji BM25 (dług techniczny)

Własna klasa BM25 jest powielona w co najmniej trzech miejscach: `rag_common.py`,
skrypty testowe `test_model_*_rag.py`, `analytics/Other/diagnostic_hybrid.py`.

**Problem:** poprawka/zmiana parametrów (k1, b, stop-words) musi być nanoszona w wielu plikach;
ryzyko cichego rozjazdu między ewaluacją produkcyjną a diagnostyczną.

## 3. Twarde, absolutne ścieżki Windows (reprodukowalność)

Liczne ścieżki typu `d:/MGR_2026/...` zaszyte w skryptach treningowych, RAG i ewaluacji
(np. dataset paths w `finetune_*`, `DATASET_PATH`, `BASE_NEW = Path("d:/MGR_2026/RAG_NEW")`).

**Problem:** projekt **nie uruchomi się na innej maszynie / Linux / po przeniesieniu**.
Dla pracy naukowej to bariera reprodukowalności (recenzent nie odtworzy wyników).
Mechanizmy specyficzne dla Windows (zapobieganie uśpieniu przez `ctypes`) cicho zawiodą na Linux.

## 4. Kruche parsowanie regex (wrażliwość na format)

Kluczowe dane wyciągane są regexami zależnymi od dokładnego formatowania:
- ekstrakcja kontekstu: `r"Kontekst:\n(.+?)\n\nPytanie:"`,
- pary QA w `gen_qa.py` / `create_dataset.py`,
- wyodrębnienie pytania w deduplikacji.

**Problem:** drobna zmiana białych znaków/separatora → pusty `expected_context` i brak
możliwości policzenia metryki retrievalu (cicha degradacja, nie błąd).

## 5. Cicha detekcja domeny z fallbackiem

Domena ustalana regexem z nazwy ścieżki adaptera (`r'model_(uokik|rynek|opieka)'`) z
**cichym fallbackiem do `uokik`**, gdy wzorzec nie pasuje.

**Problem:** przy zmianie konwencji nazewnictwa testy/trening mogą po cichu użyć złej domeny
(zła domena = zły indeks RAG i zły system prompt), bez ostrzeżenia.

## 6. Metryka P@k oparta na dopasowaniu prefiksu 120 znaków

`rag_context_hit` sprawdza dopasowanie pierwszych 120 znaków expected vs chunk.

**Problem:** semantycznie poprawny, ale sparafrazowany/przycięty chunk bywa liczony jako "miss",
co **zaniża** Precision@k. Metryka zależy też od deterministycznego chunkingu — zmiana podziału
sztucznie zmienia wynik. 120 znaków bywa zbyt mało dla unikalności w obrębie domeny.

## 7. Rozjazd dokumentacja ↔ kod

- `pipeline_datasetu.md` wymienia `eurollm_new/finetune.py` i `bielik_new/finetune.py` jako
  uniwersalne, podczas gdy Bielik i PLLuM mają **osobne** skrypty `finetune_{opieka|rynek|uokik}.py`
  (tylko EuroLLM jest sparametryzowany domeną).
- `PDF_to_txt.py` odwołuje się do nieistniejących katalogów (`pdf_pipeline/`,
  `xxx_Dataset_analysis/`) — zob. `05_niezbedne_poprawki.md`.

**Problem:** dokumentacja nie odzwierciedla stanu kodu — utrudnia recenzję i wprowadza w błąd.

## 8. Powielone skrypty treningowe per domena (utrzymanie)

Bielik i PLLuM: po 3 niemal identyczne skrypty `finetune_{domena}.py` (~500+ linii każdy),
różniące się głównie system promptem i ścieżką datasetu.

**Problem:** każda zmiana logiki treningu wymaga edycji w 6 plikach — wzór EuroLLM
(jeden skrypt + `--domain`) jest lepszy i powinien być uogólniony.

## 9. Niekompletny `requirements.txt` (root)

Główny `requirements.txt` zawiera tylko `openai`, `python-dotenv`, `tqdm`. Pełne zależności
ML są w osobnym `model_training/requirements-training.txt`.

**Problem:** brak jednego, kompletnego manifestu zależności utrudnia odtworzenie środowiska.

## 10. Brak zarządzania kosztem/cache'owaniem przy ewaluacji

- `similarity_model.encode()` wołane per pojedynczą odpowiedź zamiast batchowo.
- LLM-judge oraz generacja wymagań/QA wołają OpenAI bez cache wyników → koszt i brak determinizmu.

**Problem:** kosztowne i niedeterministyczne; trudniej odtworzyć dokładnie te same liczby.

---

### Podsumowanie słabych stron

Najpoważniejsza jest **niespójność protokołu ewaluacji RAG (pkt 1)** — to ograniczenie
metodologiczne, które należy jawnie zaadresować w pracy. Pozostałe (twarde ścieżki, duplikacja
BM25, kruche regexy, rozjazd dokumentacja↔kod) to **dług techniczny** obniżający reprodukowalność,
ale nieprzekreślający trafności metody. Konkretne, blokujące błędy zebrano w
`05_niezbedne_poprawki.md`; możliwe usprawnienia — w `04_inne_rozwiazania.md`.
