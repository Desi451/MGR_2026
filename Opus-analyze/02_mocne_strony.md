# 02 — Mocne strony projektu

> Framing akademicki — argumenty do obrony. Każda teza poparta odwołaniem do kodu.

## 1. Metodologicznie spójny, powtarzalny potok 5-fazowy

Potok `x_Dastaset_pipeline/` ma jasno rozdzielone, numerowane etapy (1→5) z czytelnym
kontraktem wejście/wyjście (zob. `01_flow_aplikacji.md`). Reprodukowalność wzmocniona
stałym `seed=42` przy próbkowaniu i podziale train/val.

**Argument do obrony:** architektura jest *audytowalna* — każdy artefakt da się prześledzić
od PDF aż po finalny JSONL, co spełnia wymóg transparentności metody badawczej.

## 2. Wielowarstwowa kontrola jakości danych

Dataset nie jest "surowym" wyjściem LLM — przechodzi przez kaskadę filtrów:

- **Filtr anty-technologiczny** (`generate_req.py`, `ZAKAZANE_TERMINY`): wymusza
  agnostyczność technologiczną wymagań (mapowanie pojęć technicznych na opisy funkcjonalne).
- **Walidacja schematu** (`waliduj_wymaganie()`): wymusza klucze `historia_uzytkownika` +
  `kryteria_akceptacji`, z auto-naprawą angielskich kluczy.
- **Anti-slop** (`oczysc_i_waliduj_odpowiedz()` w `gen_qa.py`): usuwa frazy-zapychacze
  ("Na podstawie...", "Zgodnie z..."), odrzuca odpowiedzi-pytania i slogany niefunkcjonalne.
- **Deduplikacja Jaccard** (`delete_duplitactes.py`, próg 0.75): redukuje data leakage i
  zwiększa różnorodność pytań.

**Argument do obrony:** świadoma inżynieria danych (data-centric AI) — jakość datasetu jest
traktowana jako pierwszorzędny czynnik wyniku, nie efekt uboczny.

## 3. Trening rejekcji / przykłady negatywne

`gen_qa.py` celowo generuje **1 parę rejekcyjną** na fragment (pytanie czysto techniczne,
nieobecne w wymaganiach → wymuszona formuła odmowy). To trening *kalibracji niewiedzy*.

**Argument do obrony:** model uczy się **odmawiać** zamiast halucynować przy braku kontekstu —
istotne dla zastosowań administracyjno-prawnych, gdzie fałszywa pewność jest kosztowna.

## 4. Sofistykowany, hybrydowy RAG

`rag_common.py` łączy:
- **Dense retrieval** (FAISS `IndexFlatIP` + `intfloat/multilingual-e5-large`, prefiksy
  `query:`/`passage:` zgodnie z wymogami E5).
- **Sparse retrieval** (własny **BM25** z polskimi stop-words i tokenizacją).
- **Fuzję RRF** (`1/(60+rank)`).
- **Cross-encoder reranking** (`sdadas/polish-reranker-roberta-v3`).

**Argument do obrony:** to architektura *state-of-the-art* dla języka polskiego — hybryda
gęsto-rzadka adresuje słabości każdej metody z osobna (BM25 łapie dosłowne dopasowania
terminologiczne, dense łapie semantykę), a reranker poprawia precyzję top-1.

## 5. Świadomy dobór modeli i techniki treningu

Wybór **polskojęzycznych** modeli (Bielik, PLLuM, EuroLLM) zamiast generycznych anglojęzycznych
oraz **QLoRA** (4-bit nf4 + LoRA) to decyzje uzasadnione domeną i ograniczeniami sprzętowymi
(VRAM). Maskowanie etykiet (trening tylko na odpowiedzi asystenta) jest poprawną praktyką.

**Argument do obrony:** dobór jest *uzasadniony empirycznie* (język polski) i *praktycznie*
(parameter-efficient fine-tuning umożliwia trening modeli 8-11B na pojedynczym GPU).

## 6. Wielowymiarowa, rygorystyczna ewaluacja

Projekt nie poprzestaje na jednej metryce:
- **Similarity** (cosinus na e5-large) — jakość semantyczna odpowiedzi.
- **Precision@k / RAG-HIT** — jakość samego retrievalu (oddzielona od jakości generacji).
- **LLM-as-a-Judge** (skala 1-5) z **obsługą semantyki RAG-HIT** — odmowa przy braku kontekstu
  oceniana wysoko, halucynacja nisko.
- **Diagnostyka** (`diagnostic_reranker.py`, `diagnostic_hybrid.py`) — analiza wkładu rerankera
  i BM25 (improvements/regressions, Recall@5).

**Argument do obrony:** rozdzielenie metryk retrievalu i generacji pozwala wskazać *źródło*
błędu (złe wyszukiwanie vs zła synteza) — to dojrzała metodologia ewaluacji systemów RAG.

## 7. Solidna inżynieria operacyjna treningu

`orchestrator.py`: auto-resume z checkpointów, early stopping, `LossMonitorCallback`,
selektywne pomijanie modeli (`--skip-*`), tryb `--dry-run`. Logowanie na każdym etapie pipeline.

**Argument do obrony:** infrastruktura jest *odporna na przerwania* (długie treningi) i
*reprodukowalna*, co umożliwia rzetelne porównanie modeli w identycznych warunkach.

## 8. Spójna dokumentacja architektury

`.antigravity/project_description/` (m.in. `pipeline_datasetu.md`) opisuje zamierzoną architekturę
z diagramem mermaid i opisem etapów — wartościowy materiał do rozdziału metodologicznego pracy.

---

### Podsumowanie mocnych stron

Projekt prezentuje **dojrzałe, data-centryczne podejście** do budowy i ewaluacji systemu RAG
dla języka polskiego: powtarzalny pipeline, wielowarstwowa kontrola jakości, trening kalibracji
niewiedzy, hybrydowy retrieval i wielowymiarowa ewaluacja. To solidna podstawa naukowa pracy.
Wskazane usterki (zob. `03_slabe_strony.md`, `05_niezbedne_poprawki.md`) mają charakter
operacyjny i nie podważają trafności samej metody.
