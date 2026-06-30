# 01 — Przepływ aplikacji (Flow projektu MGR_2026)

> Raport weryfikacyjny. Framing akademicki (obrona pracy mgr).
> Skrypty czysto testowe pominięto w ocenie; rdzeń produkcyjny `rag_common.py` uwzględniono.

## 1. Cel i teza projektu

Projekt realizuje fine-tuning (QLoRA, kwantyzacja 4-bit) trzech polskojęzycznych modeli
językowych i ich ewaluację w architekturze **RAG** (Retrieval-Augmented Generation) na trzech
niezależnych domenach administracyjno-prawnych:

| Domena | Znaczenie | Źródło |
|---|---|---|
| `uokik` | Urząd Ochrony Konkurencji i Konsumentów | `uokik.pdf` |
| `opieka` | System Opieka (Urząd Miasta Krakowa) | `opieka.pdf` |
| `rynek`  | Domena rynkowa | `rynek.pdf` |

| Model | Baza HuggingFace | Rozmiar |
|---|---|---|
| **Bielik-11B-v3.0-Instruct** | `speakleash/Bielik-11B-v3.0-Instruct` | 11B |
| **EuroLLM-9B-Instruct** | `utter-project/EuroLLM-9B-Instruct` | 9B |
| **Llama-PLLuM-8B-instruct** | `CYFRAGOVPL/Llama-PLLuM-8B-instruct` | 8B |

**Rola PDF jako bazy inspiracyjnej (seed).** Kluczowe dla obrony: dokumenty PDF (OPZ —
Opis Przedmiotu Zamówienia, specyfikacje) **nie są przepisywane sztywno**. Stanowią
*materiał wejściowy (seed)*, na bazie którego model-nauczyciel (OpenAI `gpt-4o-mini`)
**syntetyzuje** wymagania funkcjonalne i pary QA. Augmentacja generatywna tworzy zbiór
o jakości i pokryciu wykraczającym poza oryginalny tekst, zachowując grounding w treści źródła.

## 2. Diagram blokowy całości

```
                       ŹRÓDŁO (seed)
                    ┌──────────────────┐
                    │  PDF: uokik /    │
                    │  opieka / rynek  │
                    └────────┬─────────┘
                             │  PyMuPDF, chunking na granicach zdań
              ┌──────────────▼───────────────┐
   ETAP 1     │ 1.pdf/PDF_to_txt.py          │  → output/*.txt (=== CZĘŚĆ X/Y ===)
              └──────────────┬───────────────┘
                             │  OpenAI gpt-4o-mini (synteza)
              ┌──────────────▼───────────────┐
   ETAP 2     │ 2.requirements/generate_req  │  → req_*.json
              │  + audit_requirements.py     │    (historyjka + kryteria + kontekst_zrodlowy)
              └──────────────┬───────────────┘
                             │  OpenAI gpt-4o-mini (3-6 QA + 1 rejekcyjna)
              ┌──────────────▼───────────────┐
   ETAP 3     │ 3.Qa/gen_qa.py               │  → dataset_*.txt
              │  + delete_duplitactes.py     │    (dedup Jaccard 0.75)
              └──────────────┬───────────────┘
                             │  ekstrakcja regex → ChatML
              ┌──────────────▼───────────────┐
   ETAP 4     │ 4.dataset/create_dataset.py  │  → jsonl/ , jsonl_with_context/ , txt/
              └──────────────┬───────────────┘
                             │  tokenizacja, kontrola długości
              ┌──────────────▼───────────────┐
   ETAP 5     │ 5.dataset_check/check_length │  → rekomendacja MAX_SEQ_LENGTH
              └──────────────┬───────────────┘
                             │
        ┌────────────────────┴─────────────────────┐
        │                                            │
┌───────▼────────┐                        ┌──────────▼──────────┐
│ TRENING        │                        │ RAG (build index)   │
│ orchestrator.py│                        │ RAG_NEW/build_index │
│ QLoRA per model│                        │ FAISS per domena    │
└───────┬────────┘                        └──────────┬──────────┘
        │              EWALUACJA W CZASIE TESTU       │
        └────────────────────┬───────────────────────┘
                ┌────────────▼─────────────┐
                │ rag_common.py            │
                │ retrieval → RRF →        │
                │ reranking → generacja    │
                └────────────┬─────────────┘
                             │  metryki: similarity (e5), P@k, RAG-HIT
              ┌──────────────▼───────────────┐
              │ analytics/ (LLM-judge 1-5)   │  → evaluation_results/
              │ analytics-graphs/ (wykresy)  │  → *.png
              └──────────────────────────────┘
```

## 3. Tabela artefaktów (wejście → skrypt → wyjście)

| Etap | Skrypt | Wejście | Wyjście | Format |
|---|---|---|---|---|
| 1 | `1.pdf/PDF_to_txt.py` | `*.pdf` | `1.pdf/output/*.txt` | chunki `=== CZĘŚĆ X/Y ===` |
| 2 | `2.requirements/generate_req.py` | `*.txt` | `2.requirements/output/req_*.json` | JSON: historyjka + kryteria + kontekst_zrodlowy |
| 2 | `2.requirements/audit_requirements.py` | `req_*.json` | raport audytu | log/JSON |
| 3 | `3.Qa/gen_qa.py` | `req_*.json` | `3.Qa/output/dataset_*.txt` | bloki `Kontekst/Pytanie/Odpowiedź/---` |
| 3 | `3.Qa/delete_duplitactes.py` | `dataset_*.txt` | nadpisany `dataset_*.txt` | dedup Jaccard 0.75 |
| 4 | `4.dataset/create_dataset.py` | `dataset_*.txt` | `jsonl/`, `jsonl_with_context/`, `txt/` | JSONL ChatML |
| 5 | `5.dataset_check/check_length.py` | `*_with_ctx.jsonl` | raport konsolowy | rekomendacja `MAX_SEQ_LENGTH` |
| 5 | `5.dataset_check/update_system_prompt.py` | `*.jsonl` | zaktualizowany `*.jsonl` | masowa zmiana system prompt |

## 4. Format rekordu treningowego (ChatML, z kontekstem)

```json
{"messages": [
  {"role": "system", "content": "[system prompt per domena]"},
  {"role": "user", "content": "Na podstawie poniższego kontekstu, odpowiedz na pytanie.\n\nKontekst:\n[historyjka + kryteria]\n\nPytanie: [pytanie]"},
  {"role": "assistant", "content": "[odpowiedź merytoryczna lub formuła odmowy]"}
]}
```

Dwie wersje datasetu: **bez kontekstu** (`jsonl/`) oraz **z kontekstem** (`jsonl_with_context/`).
Trening i testy używają wersji z kontekstem (`dataset_*_with_ctx.jsonl`).

## 5. Trening — orkiestracja

`model_training/orchestrator.py` (subprocess z live stdout/stderr):
- Argumenty: `--domain {uokik|rynek|opieka}`, `--test`, `--test-only`, `--dry-run`,
  `--skip-{eurollm|pllum|bielik}`.
- Auto-resume z najnowszego checkpointu (walidacja `trainer_state.json`).
- QLoRA: `BitsAndBytesConfig(load_in_4bit, nf4, double_quant)` + PEFT LoRA.
  - Bielik: r=16, α=32 · EuroLLM/PLLuM: r=32, α=64 · dropout 0.05.
  - batch=2, grad_accum=16 (efektywny 32), 3 epoki, early stopping (patience=3), scheduler cosine.
- Maskowanie etykiet: trening wyłącznie na części `assistant` (system+user maskowane).
- Wyjście adapterów: `model_training/{model}_new/model_{domena}_v5/` (oraz `v6_groupsplit` dla uokik).

## 6. Przepływ RAG w czasie testu (rdzeń: `model_training/rag_common.py`)

```
1. SETUP: model bazowy + adapter LoRA (PeftModel); embeddingi intfloat/multilingual-e5-large;
   FAISS IndexFlatIP per domena; korpus BM25; opcjonalny cross-encoder; dataset *_with_ctx.jsonl.

2. PER PYTANIE (100 próbek, seed=42, tylko nie-rejekcyjne):
   A. Ekstrakcja: raw_question + expected_context (regex "Kontekst:\n...\n\nPytanie:").
   B. Retrieval hybrydowy:
        FAISS:  "query: {pytanie}" → top-20
        BM25:   tokenizacja PL + stop-words → top-20
        RRF:    1/(60+rank), fuzja rankingów
   C. Reranking (gdy USE_RERANKER=1): cross-encoder sdadas/polish-reranker-roberta-v3 → top-1.
   D. Prompt: system (z datasetu) + "Kontekst:\n{retrieved}\n\nPytanie: {pytanie}"
        (ChatML dla Bielik/EuroLLM, Llama-3 dla PLLuM).
   E. Generacja: temp=0.1, top_p=1.0, max_new_tokens=512, repetition_penalty≈1.05.
   F. Metryki: similarity = cosinus(e5(generated), e5(expected)); rag_context_hit = prefiks 120 zn.

3. AGREGACJA: avg_similarity, rag_precision_at_k (P@1 Bielik/EuroLLM, P@5 PLLuM).

4. WYJŚCIE: model_training/{model}/test_results/test_{domena}_rag_{timestamp}.json
```

## 7. Ewaluacja końcowa i wizualizacja

- **LLM-as-a-Judge**: `analytics/TestDatasetOpenAi/evaluate_with_scale_openai.py` — ocena
  w skali 1-5 (`evalutaion_scale.md`), z obsługą semantyki RAG-HIT (odmowa przy braku kontekstu
  = wynik wysoki; halucynacja przy braku kontekstu = wynik niski). Wyjście: `analytics/evaluation_results/`.
- **Diagnostyka retrievalu**: `analytics/Other/diagnostic_reranker.py`, `diagnostic_hybrid.py`.
- **Wykresy**: `analytics-graphs/generate_graphs.py` — krzywe strat, porównania cross-model
  i cross-domain, P@k, rozkład similarity (`analytics-graphs/output/*.png`).
- **Budżet tokenów**: `project_analysis/token/token_counter.py` (estymacja ~znaki/3.5).

## 8. Macierz konfiguracji (modele × domeny × wersje)

| Model | uokik | rynek | opieka | RAG retriever | TOP_K do LLM |
|---|---|---|---|---|---|
| Bielik-11B | v5 / v6_groupsplit | v5 | v5 | hybryda + reranker | 1 |
| EuroLLM-9B | v5 | v5 | v5 | hybryda + reranker | 1 |
| PLLuM-8B | v5 / v6_groupsplit | v5 | v5 | tylko FAISS | 5 |

> Uwaga metodologiczna (rozwinięta w `03_slabe_strony.md`): różnica retrievera i TOP_K między
> PLLuM a pozostałymi modelami sprawia, że metryki P@1 i P@5 nie są bezpośrednio porównywalne.
