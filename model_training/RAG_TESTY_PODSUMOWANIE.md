# RAG w skryptach testowych — podsumowanie

Dokument opisuje, w jaki sposób skrypty testowe w [model_training/](.) wykorzystują RAG
do ewaluacji fine-tunowanych modeli (Bielik, EuroLLM, PLLuM) w domenach `uokik`, `rynek`, `opieka`.

## Skrypty testowe

| Model | Skrypt | Retriever | TOP_K do LLM | Reranker |
|-------|--------|-----------|--------------|----------|
| Bielik-11B | [bielik_new/test_model_rag.py](bielik_new/test_model_rag.py) | Hybrydowy (FAISS + BM25 + RRF) | 1 | TAK (domyślnie) |
| EuroLLM-9B | [eurollm_new/test_model_rag.py](eurollm_new/test_model_rag.py) | Hybrydowy (FAISS + BM25 + RRF) | 1 | TAK (domyślnie) |
| PLLuM-8B | [pllum_new/test_model_uokik_rag.py](pllum_new/test_model_uokik_rag.py) | Tylko FAISS (dense) | 5 | NIE |
| PLLuM-8B | [pllum_new/test_model_rynek_rag.py](pllum_new/test_model_rynek_rag.py) | Tylko FAISS (dense) | 5 | NIE |
| PLLuM-8B | [pllum_new/test_model_opieka_rag.py](pllum_new/test_model_opieka_rag.py) | Tylko FAISS (dense) | 5 | NIE |

> **Uwaga o niespójności:** Bielik i EuroLLM używają nowszego, hybrydowego retrievera z rerankerem
> i przekazują do modelu **1** najlepszy chunk. PLLuM używa starszego, czysto wektorowego FAISS
> i przekazuje **5** chunków. Wyniki RAG między modelami nie są więc w pełni porównywalne.

## Źródła wiedzy (indeks)

Dla każdej domeny ładowane są dwa pliki z `RAG_NEW/{domena}/`:
- `preprocessing_faiss_index.bin` — indeks wektorowy FAISS
- `preprocessing_doc_chunks.json` — lista chunków tekstowych (korpus)

## Komponenty RAG

### 1. Embedding (dense)
- Model: `intfloat/multilingual-e5-large`
- Zapytanie poprzedzane prefiksem `query: ` (wymóg modeli E5)
- Embeddingi normalizowane (`normalize_embeddings=True`)

### 2. BM25 (sparse) — tylko Bielik / EuroLLM
- Własna implementacja BM25 (`k1=1.5`, `b=0.75`) z listą polskich stop-słów
- Tokenizacja: lowercase, usunięcie znaków niealfanumerycznych, odrzucenie stop-słów i tokenów ≤1 znak

### 3. Fuzja RRF (Reciprocal Rank Fusion) — tylko Bielik / EuroLLM
- FAISS pobiera 20 kandydatów, BM25 pobiera 20 kandydatów
- Łączenie rankingów wzorem `1 / (rrf_k + rank)`, gdzie `rrf_k = 60`
- `distance` w raporcie = wynik RRF (zachowane dla kompatybilności)

### 4. Reranker (cross-encoder) — tylko Bielik / EuroLLM
- Model: `sdadas/polish-reranker-roberta-v3` (z `RAG_NEW.cross_encoder.reranker.CrossEncoderReranker`)
- Sterowany zmienną `USE_RERANKER` (domyślnie włączony)
- Pipeline: FAISS/BM25/RRF zwraca `FAISS_TOP_K=5` kandydatów → reranker wybiera `TOP_K_RETRIEVER=1`
- Przy braku rerankera retriever od razu zwraca `TOP_K_RETRIEVER`

## Przebieg pojedynczego testu

1. Wczytanie datasetu `dataset_{domena}_with_ctx.jsonl` z `4.dataset/output/jsonl_with_context/`.
2. **System message pobierany z datasetu** (`get_system_message_from_dataset` — pierwsza próbka), nie z kodu.
3. Próbkowanie pytań (`seed=42`, domyślnie 100): **tylko pytania merytoryczne** — odrzucane są
   syntetyczne odmowy (dopasowanie po `_REFUSAL_PATTERNS`), bo FAISS i tak znajdzie poprawny kontekst.
4. Z pola `user` wyodrębniane są:
   - `raw_question` — samo pytanie (po `Pytanie:`), używane jako zapytanie do RAG,
   - `expected_context` — „złoty standard" kontekstu (między `Kontekst:` a `Pytanie:`).
5. RAG pobiera świeży kontekst dla `raw_question` (retrieve → opcjonalny rerank).
6. Budowa promptu: `Kontekst:\n{retrieved}\n\nPytanie: {raw_question}` + system message.
   - Bielik/EuroLLM: `tokenizer.apply_chat_template` (fallback ChatML `<|im_start|>`).
   - PLLuM: ręczny szablon nagłówków Llama-3 (`<|start_header_id|>`).
7. Generacja: `temperature=0.1`, `top_p=1.0`, `do_sample=True`, `max_new_tokens=512`,
   `repetition_penalty=1.05` (EuroLLM dodatkowo `no_repeat_ngram_size=3`, `repetition_penalty=1.2`).

## Metryki w raporcie

- **avg_similarity_score** — średnie podobieństwo kosinusowe (embeddingi E5-large) między
  odpowiedzią modelu a `expected_answer` z datasetu.
- **rag_precision_at_k** — odsetek `context_hit`: czy `expected_context` znalazł się wśród
  pobranych chunków. Dopasowanie prefiksowe na pierwszych 120 znakach (`compute_context_hit`).
  - Bielik/EuroLLM: faktycznie Precision@1, PLLuM: Precision@5.

## Wyniki

Zapisywane jako JSON do `{model}/test_results/test_{domena}_rag_{timestamp}.json`
(metadata + lista wyników per pytanie). Następny krok wg skryptów: ewaluacja LLM-as-judge.

## Powiązanie z system promptem

Test **zawsze** czyta system prompt z datasetu (`jsonl_with_context`). Orchestrator przy testach
ustawia tylko ścieżkę adaptera i liczbę pytań — nie nadpisuje promptu.

Przyjęto, że **źródłem prawdy jest prompt treningowy** (domenowy). Datasety `uokik` i `opieka`
zostały wyrównane do promptów, którymi trenowano Bielika/PLLuM, a generator `create_dataset.py`
zmieniono na słownik `SYSTEM_PROMPTS` per-domena (trwałość przy regeneracji). `rynek` bez zmian
(wszystkie modele trenowały tu na tym samym, generycznym prompcie). Wymaga to **przetrenowania
EuroLLM** dla `uokik`+`opieka` (uczył się na starym, generycznym prompcie z datasetu).
