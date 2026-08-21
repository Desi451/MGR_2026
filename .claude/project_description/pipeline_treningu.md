# Pipeline Treningu i Ewaluacji Modeli (model_training / RAG_NEW / analytics)

Niniejszy dokument opisuje etap następujący po [Dastaset_pipeline](file:///d:/MGR_2026/Dastaset_pipeline) (zob. [pipeline_datasetu.md](file:///d:/MGR_2026/.claude/project_description/pipeline_datasetu.md)): budowę indeksów RAG, fine-tuning QLoRA trzech modeli, testowanie w architekturze RAG oraz ewaluację i wizualizację wyników. Opis zweryfikowano bezpośrednio względem kodu (nie tylko względem wcześniejszych notatek analitycznych w [Opus-analyze/](file:///d:/MGR_2026/Opus-analyze)).

### Modele i domeny

| Model | Baza HuggingFace | Rozmiar | Katalog | Skrypt fine-tuningu |
|---|---|---|---|---|
| **Bielik-11B-v3.0-Instruct** | `speakleash/Bielik-11B-v3.0-Instruct` | 11B | [bielik_new](file:///d:/MGR_2026/model_training/bielik_new) | osobny plik per domena: `finetune_{opieka,opieka_v2,rynek,uokik}.py` |
| **EuroLLM-9B-Instruct** | `utter-project/EuroLLM-9B-Instruct` | 9B | [eurollm_new](file:///d:/MGR_2026/model_training/eurollm_new) | jeden uniwersalny `finetune.py --domain {opieka,opieka_v2,rynek,uokik}` |
| **Llama-PLLuM-8B-instruct** | `CYFRAGOVPL/Llama-PLLuM-8B-instruct` (zaszyty na stałe, nie z env) | 8B | [pllum_new](file:///d:/MGR_2026/model_training/pllum_new) | osobny plik per domena: `finetune_{opieka,opieka_v2,rynek,uokik}.py` |

> [!IMPORTANT]
> Domeny są dziś **cztery**, nie trzy: `uokik`, `rynek`, `opieka` (wersja podstawowa HIS+EOD) i `opieka_v2` (wersja rozszerzona HIS+ERP+EOD — zob. [comparison_opieka/raport_porownania.md](file:///d:/MGR_2026/comparison_opieka/raport_porownania.md)). `opieka_v2` ma własny indeks RAG, dataset i skrypty treningowe, ale [orchestrator.py](file:///d:/MGR_2026/model_training/orchestrator.py) obsługuje jako `--domain` tylko `{opieka_v2, rynek, uokik}` — samodzielna `opieka` (v1) jest dziś osiągalna wyłącznie przez ręczne wywołanie `finetune_opieka.py` / testu z pominięciem orkiestratora.

---

## Schemat blokowy

```mermaid
graph TD
    A["req_*.json (Etap 2) + dataset_*_with_ctx.jsonl (Etap 4/5)"] -->|RAG_NEW/build_index.py --domain| B["Indeksy per domena:<br/>preprocessing_faiss_index.bin<br/>preprocessing_doc_chunks.json"]
    A -->|orchestrator.py --domain X| C{"Sekwencyjny trening 3 modeli<br/>domyślnie 3 serie hiperparametrów (_v7_s1/s2/s3)"}
    C -->|"bielik_new/finetune_{domena}.py"| D1["Adapter LoRA Bielik-11B"]
    C -->|"eurollm_new/finetune.py --domain"| D2["Adapter LoRA EuroLLM-9B"]
    C -->|"pllum_new/finetune_{domena}.py"| D3["Adapter LoRA PLLuM-8B"]
    D1 & D2 & D3 -->|"test_model*_rag.py → rag_common.run_evaluation()"| E["Testy RAG: hybryda FAISS+BM25+RRF<br/>+ reranker cross-encoder, top_k=1<br/>(ujednolicone dla wszystkich 3 modeli)"]
    B --> E
    E -->|"test_{domena}_rag_{timestamp}.json"| F["analytics/TestDatasetOpenAi/<br/>evaluate_with_scale_openai.py"]
    F -->|"LLM-as-a-Judge gpt-5.4-mini, skala 1-5"| G["analytics/evaluation_results/{model}/"]
    G -->|generate_eval_graphs.py| H["Wykresy 07-11: ocena LLM-judge,<br/>korelacja similarity↔ocena, wpływ RAG-HIT"]
    D1 & D2 & D3 -->|generate_graphs.py| H2["Wykresy 01-06: loss curves,<br/>eval loss cross-model/domain, P@k, similarity"]
```

---

## 1. Budowa indeksu RAG (`RAG_NEW/`)

* **Cel:** Zbudowanie bazy wiedzy do wyszukiwania kontekstowego (retrieval), niezależnej od treningu, używanej identycznie przez wszystkie 3 modele podczas testów.
* **[build_index.py](file:///d:/MGR_2026/RAG_NEW/build_index.py):** dla każdej domeny (`--domain {uokik|opieka|opieka_v2|rynek}`, domyślnie wszystkie) wczytuje `req_*.json` z Etapu 2, grupuje chunki na poziomie pojedynczej historyjki użytkownika (historyjka + kryteria akceptacji = jeden chunk, prefiks `passage:`), enkoduje embeddingiem `intfloat/multilingual-e5-large` (1024d) i zapisuje `preprocessing_faiss_index.bin` (FAISS `IndexFlatIP`) oraz `preprocessing_doc_chunks.json` do `RAG_NEW/{domena}/`. Liczy też Precision@5 na próbce (domyślnie 50) i zapisuje zbiorczy raport do [build_report.json](file:///d:/MGR_2026/RAG_NEW/build_report.json).
* **[verify_rag.py](file:///d:/MGR_2026/RAG_NEW/verify_rag.py):** czysto diagnostyczny — sprawdza spójność indeksu (liczba chunków vs wektorów, duplikaty, zgodność wymiaru), liczy Precision@5 na 100 losowych próbkach. Obsługuje tylko `{uokik|opieka|rynek}` — brak wpisu dla `opieka_v2`.
* **[cross_encoder/reranker.py](file:///d:/MGR_2026/RAG_NEW/cross_encoder/reranker.py):** klasa `CrossEncoderReranker` (domyślnie `sdadas/polish-reranker-roberta-v3`, konfigurowalna zmienną `RAG_RERANKER_MODEL`), używana w rdzeniu ewaluacji ([sekcja 4](#4-testowanie-rag-rdzeń-model_trainingrag_commonpy)).

---

## 2. Orkiestracja treningu (`model_training/orchestrator.py`)

Sekwencyjny trening + test 3 modeli dla jednej domeny naraz, jako podprocesy (`finetune_*.py` / `test_model*_rag.py`) sterowane zmiennymi środowiskowymi `FINETUNE_*`.

* **CLI:** `--domain {opieka_v2|rynek|uokik}` (domyślnie `opieka_v2`) · `--dry-run` · `--test` · `--test-only` (implikuje `--test`) · `--no-series` (wyłącza sweep 3 serii) · `--skip-{eurollm|pllum|bielik}` (całkowite pominięcie modelu) · `--run-pllum` / `--run-bielik` (kompatybilność wsteczna).
* **Sweep serii:** domyślnie (bez `--no-series`) uruchamia **3 serie eksperymentalne** per model z różnymi hiperparametrami LoRA/LR/`max_seq_length`, zapisywane do katalogów z sufiksem `_v7_s1` / `_s2` / `_s3` (dla `rynek` + Bielik istnieją tylko `s1`/`s2` — brak `s3`).
* Auto-resume z checkpointu (walidacja `trainer_state.json`), kolorowe logi na żywo, podsumowanie czasu wykonania każdego etapu.
* Domyślna ścieżka adaptera w trybie bez sweepu to katalog z sufiksem `_v5`, którego dla `eurollm_new` i większości `pllum_new` **nie ma na dysku** (istnieją tylko `_v7_s*`) — w praktyce używa się `--test-only` razem ze sweepem, nie samego `--test-only --no-series`.

---

## 3. Fine-tuning QLoRA — specyfika per model

Wspólna baza: kwantyzacja 4-bit (`BitsAndBytesConfig`, `nf4`, double-quant) + PEFT LoRA, maskowanie etykiet (trening wyłącznie na części `assistant`), auto-resume, early stopping.

| | Bielik-11B | EuroLLM-9B | PLLuM-8B |
|---|---|---|---|
| Skrypty per domena | 4 osobne pliki | **1 uniwersalny** (`--domain`) | 4 osobne pliki |
| LoRA r / α (domyślne w kodzie) | r=16 / α=32 (opieka*, uokik) · r=32 / α=32 (rynek) | r=32 / α=64, dropout=0.08 | r=32 / α=64 (opieka*, uokik) · r=32 / α=32 (rynek) |
| `MAX_SEQ_LENGTH` | 1024 | 800 | 800 (opieka_v2/rynek) · 1024 (opieka/uokik) |
| Format promptu | ChatML (`<`\|im_start\|`>`) | `chat_template` natywny | ręczny format Llama-3 (zapobiega rozjazdowi trening↔test) |
| Skrypt testowy RAG | 1 generyczny [test_model_rag.py](file:///d:/MGR_2026/model_training/bielik_new/test_model_rag.py) (domena wykrywana z nazwy adaptera) | 1 generyczny [test_model_rag.py](file:///d:/MGR_2026/model_training/eurollm_new/test_model_rag.py) | **osobny `test_model_{domena}_rag.py` per domena**, konfiguracja wyłącznie przez zmienne env (`PLLUM_NEW_ADAPTER_PATH`, `TEST_NUM_QUESTIONS`, `USE_RERANKER`, `FAISS_TOP_K`) |

> [!NOTE]
> Wartości LoRA/`MAX_SEQ_LENGTH` powyżej to domyślne wartości zaszyte w poszczególnych skryptach `finetune_*.py`. `orchestrator.py` w trybie sweepu (domyślnym) nadpisuje część z nich per seria zmiennymi `FINETUNE_*` — dokładne wartości dla `_s1/_s2/_s3` należy sprawdzić bezpośrednio w `orchestrator.py`, nie zostały tu przepisane, aby uniknąć nieaktualnych liczb.

> [!NOTE]
> `bielik_new` i `pllum_new` mają po 3 niemal identyczne skrypty `finetune_{domena}.py`; `eurollm_new/finetune.py --domain` jest wzorcem docelowym (jeden plik, parametryzacja domeną) — nieujednolicenie pozostałych dwóch modeli do tego wzorca to dług techniczny, nie błąd funkcjonalny.

---

## 4. Testowanie RAG (rdzeń: `model_training/rag_common.py`)

Jedyny współdzielony moduł retrievalu/promptowania/metryk dla wszystkich 3 modeli — gwarantuje porównywalność cross-model.

```
1. SETUP: model bazowy (4-bit) + adapter LoRA (PeftModel); embeddingi intfloat/multilingual-e5-large;
   FAISS IndexFlatIP + własny BM25 (polskie stop-words) per domena; opcjonalny cross-encoder reranker;
   dataset *_with_ctx.jsonl.

2. PER PYTANIE (domyślnie 100 próbek, seed=42, tylko pytania merytoryczne — syntetyczne
   odmowy odfiltrowane wg _REFUSAL_PATTERNS):
   A. Ekstrakcja: raw_question + expected_context (regex "Kontekst:\n...\n\nPytanie:").
   B. Retrieval hybrydowy: FAISS top-20 ("query: {pytanie}") + BM25 top-20 → fuzja RRF (1/(60+rank)).
   C. Reranking (cross-encoder) → top_k=1 — DZIŚ UJEDNOLICONE dla Bielik, EuroLLM i PLLuM
      (wrappery PLLuM wprost deklarują: "ujednolicony retriever, tak samo jak Bielik/EuroLLM").
   D. Prompt: system (z datasetu) + "Kontekst:\n{retrieved}\n\nPytanie: {pytanie}"
      (chat_template dla Bielik/EuroLLM, ręczny Llama-3 dla PLLuM).
   E. Generacja: temp=0.1, top_p=1.0, max_new_tokens=512, repetition_penalty≈1.05.
   F. Metryki: similarity = cosinus(e5(generated), e5(expected)); rag_context_hit = prefiks 120 znaków.

3. WYJŚCIE: model_training/{model}_new/test_results/test_{domena}_rag_{timestamp}.json
```

Domena, jeśli nie podana jawnie, jest wykrywana z nazwy ścieżki adaptera: `_detect_domain` → `re.search(r"model_(uokik|rynek|opieka_v2|opieka)", adapter_path)`, z **cichym fallbackiem do `"uokik"`** przy braku dopasowania (zob. [Ograniczenia](#5-ograniczenia-i-znane-usterki)).

---

## 5. Ewaluacja końcowa (analytics/)

* **LLM-as-a-Judge:** [evaluate_with_scale_openai.py](file:///d:/MGR_2026/analytics/TestDatasetOpenAi/evaluate_with_scale_openai.py) — sędzia OpenAI (domyślnie `gpt-5.4-mini`), auto-wykrywa najnowszy `test_{domena}_rag_*.json`, ocenia każdą odpowiedź wg [evalutaion_scale.md](file:///d:/MGR_2026/analytics/evalutaion_scale.md) (skala 1-5, z semantyką RAG-HIT: poprawna odmowa przy braku kontekstu = ocena wysoka, halucynacja = ocena niska; similarity **nie** wpływa na ocenę). Wynik: `analytics/evaluation_results/{model}/llm_eval_..._report.txt` + `.json`.
* **Batch runner:** [run_batch_evaluation.py](file:///d:/MGR_2026/analytics/TestDatasetOpenAi/run_batch_evaluation.py) — uruchamia ewaluator dla wielu modeli sekwencyjnie, pomija istniejące raporty (chyba że `--force`).
* **Diagnostyka retrievalu:** `analytics/Other/diagnostic_reranker.py`, `diagnostic_hybrid.py` — analiza wkładu rerankera/BM25 (Recall@5, Precision@1) poza głównym pipeline'em.
* **Wizualizacja:** [generate_graphs.py](file:///d:/MGR_2026/analytics-graphs/generate_graphs.py) → wykresy 01-06 (loss, eval loss cross-model/domain, RAG Precision@k, similarity); [generate_eval_graphs.py](file:///d:/MGR_2026/analytics-graphs/generate_eval_graphs.py) → wykresy 07-11 (ocena LLM-judge, rozkład ocen, konflikty faktograficzne, korelacja similarity↔ocena, wpływ RAG-HIT na ocenę).

---

## 5. Ograniczenia i znane usterki

Pełna lista w [Opus-analyze/05_niezbedne_poprawki.md](file:///d:/MGR_2026/Opus-analyze/05_niezbedne_poprawki.md); poniżej tylko status zweryfikowany bezpośrednio w kodzie na potrzeby tego dokumentu (stan bieżący, nie stan w chwili pisania tamtej notatki):

| Usterka | Status | Szczegóły |
|---|---|---|
| Niespójny protokół RAG (PLLuM: FAISS-only/P@5 vs Bielik/EuroLLM: hybryda+reranker/P@1) | ✅ **Naprawione** | Wszystkie 3 modele używają dziś identycznego retrievera (hybryda FAISS+BM25+RRF) i rerankera przy `top_k=1` — dawne zastrzeżenie o nieporównywalności P@1/P@5 już nie obowiązuje. |
| Brak walidacji istnienia indeksu FAISS/chunków w `rag_common.py` | 🔴 Nadal otwarte | `RAGRetriever.__init__` woła `faiss.read_index()` / `open()` bez `os.path.exists` — brak indeksu kończy się surowym wyjątkiem bez wskazania domeny. |
| Cichy fallback domeny do `"uokik"` w `rag_common._detect_domain` | 🟠 Częściowo naprawione | Regex rozszerzono o `opieka_v2`, ale mechanizm cichego fallbacku pozostał — nadal osiągalny przez `bielik_new/test_model_rag.py` i `eurollm_new/test_model_rag.py` (domyślne `--domain=None`). |
| `orchestrator.py` nie obsługuje domeny `opieka` (v1) | 🟡 Luka funkcjonalna | `--domain` akceptuje tylko `{opieka_v2, rynek, uokik}`, mimo że `finetune_opieka.py` i indeks `RAG_NEW/opieka/` istnieją dla wszystkich 3 modeli — trening/test dla `opieka` (v1) wymaga ręcznego obejścia orkiestratora. |
| `verify_rag.py` nie obsługuje `opieka_v2` | 🟡 Luka funkcjonalna | `DOMAIN_CONFIGS` ma tylko 3 wpisy (`uokik`, `opieka`, `rynek`). |
| `clean_hf_cache.py`: lista `KEEP_MODELS` nieaktualna | 🟡 Ryzyko | Nie wymienia obecnie używanych modeli bazowych (Bielik-11B-v3.0-Instruct, EuroLLM-9B-Instruct, Llama-PLLuM-8B-instruct) — uruchomienie może usunąć modele w aktywnym użyciu. |
| Zahardkodowany klucz API Cerebras (`DEFAULT_API_KEY`) | 🔴 Nadal otwarte, bezpieczeństwo | `analytics/Other/TestDatsetCarberas/evaluate_with_scale.py:13` i `test_datasets_curl.py:13` (legacy skrypty, poza głównym pipeline'em) — **zalecana natychmiastowa rotacja klucza** i przeniesienie na `os.getenv`. |

> Produkcyjny skrypt oceny (`evaluate_with_scale_openai.py`) pobiera klucz OpenAI wyłącznie z `.env` — problem dotyczy tylko zarchiwizowanej ścieżki Cerebras.
