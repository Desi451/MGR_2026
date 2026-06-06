# Krok 1: Weryfikacja Obserwacji — Audyt `wnioski_i_obserwacje.md`

## Metodologia
Porównano 9 kluczowych problemów opisanych w [wnioski_i_obserwacje.md](file:///d:/MGR_2026/project_analysis/wnioski_i_obserwacje.md) z:
- Kodem źródłowym: [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py), [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py), [delete_duplitactes.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py)
- Wynikami testów RAG: **EuroLLM 28 May** (`test_uokik_rag_20260528_174231.json`), **PLLuM 31 May** (`test_uokik_rag_20260531_154702.json`)
- Ewaluacjami sędziowskimi: `llm_eval_test_uokik_rag_20260528_174231_gpt-4o-mini.json` (50 pytań), `llm_eval_test_uokik_rag_20260526_201135_gpt-4o-mini.json` (100 pytań)

---

## 📊 Nieścisłości w Sekcji „Status Quo"

| Metryka w dokumencie | Wartość w dokumencie | Źródło w dokumencie | Zaktualizowana wartość (najnowsze testy) |
|:---|:---|:---|:---|
| Średnia ocena sędziowska | 4.24 / 5.00 | 26 May EuroLLM | **4.30 / 5.00** (28 May EuroLLM, 50q) |
| Wysoka jakość ≥4 | 81.0% | 26 May EuroLLM | **82.0%** (28 May EuroLLM) |
| Sprzeczności | 10.0% | 26 May EuroLLM | **10.0%** (bez zmian w %) |
| Trafność RAG (Precision@1) | 88.0% | brak źródła | **90.0%** (EuroLLM 28 May) / **93.0%** (PLLuM 31 May) |
| Recall@5 | 96.0% | brak źródła | ⚠️ **Nie istnieje w metadanych testów** — brak pola `recall_at_5` |

> [!WARNING]
> **Krytyczna nieścisłość**: Metryka „Recall@5 = 96.0%" nie jest potwierdzona przez żadne dane w plikach testowych. Żaden plik JSON nie zawiera pola `recall_at_5`. Wartość ta musi zostać usunięta lub zastąpiona metryką `rag_precision_at_k` (90-93%).

> [!NOTE]
> Metryki z sekcji „Status Quo" odnoszą się do testu z **26 maja**, a nie do najnowszych testów. Dokument powinien zaktualizować referencje do testów z 28 maja (EuroLLM) i 31 maja (PLLuM).

---

## 🔍 Weryfikacja 9 Problemów

### Problem 1: Szum i Slogany Biznesowe
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Model generacji | `gpt-3.5-turbo` | **`gpt-4o-mini`** (linia 20 w obu skryptach: `NAZWA_MODELU_GENERACJI = os.getenv("OPENAI_MODEL_NAME_GENERATION", "gpt-4o-mini")`) | ❌ **BŁĄD** |
| Reguła zakazu deklaratywności | Istnieje, ale brak negatywnych przykładów | Istnieje w kodzie **ORAZ** ma negatywne przykłady (anty-wzorce, linie 230-250 w `generate_req.py`) | ❌ **NIEAKTUALNY** |
| Rozwiązanie: Upgrade LLM | Zaproponowano upgrade | **Już wdrożono** — oba skrypty domyślnie używają `gpt-4o-mini` | ❌ **BŁĄD — rozwiązanie już wdrożone** |

> [!IMPORTANT]
> Problem 1 wymaga istotnej korekty. Twierdzenie, że skrypty używają `gpt-3.5-turbo`, jest **fałszywe**. Kod w obu plikach ([generate_req.py L20](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L20), [gen_qa.py L20](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L20)) domyślnie korzysta z `gpt-4o-mini`. Ponadto `generate_req.py` już zawiera negatywne przykłady (anty-wzorce) w liniach 230-250.

---

### Problem 2: Zjawisko Sztywnego Sędziego
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Model sędziujący | `gpt-4o-mini` (opisany jako problem) | Poprawnie — faktycznie `gpt-4o-mini` | ✅ OK |
| Metryka główna: Cosine Similarity | `multilingual-e5-large` | Poprawnie (w `test_model_rag.py`) | ✅ OK |
| Przykład Q32 z oceną 2/5 | Jak opisano | Brak ewaluacji sędziowskiej 31 May PLLuM — ale w 28 May (ID 32) ocena to **4/5**, nie 2/5 | ⚠️ **Numer przykładu nie pasuje** |

> [!NOTE]
> Opis problemu jest merytorycznie poprawny (sędzia GPT-4o-mini jest zbyt sztywny semantycznie), ale konkretny przykład Q32 nie pasuje do najnowszych danych. W ewaluacji z 28 maja, ID 32 otrzymał ocenę 4/5 (nie 2/5).

---

### Problem 3: Nadmierna Ostrożność (False Refusal)
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Proporcja rejekcji | ~35% | **21.9%** (861/3925 bloków w `dataset_uokik.txt`) | ❌ **BŁĄD — zawyżona proporcja** |
| Brak walidacji rejekcji w kodzie | Tak napisano | Kod **zawiera** instrukcję walidacji rejekcji (gen_qa.py, linie 192-198), ale jest to jedynie **instrukcja w prompcie**, nie programowa walidacja | ⚠️ **Częściowo poprawne** |
| Fałszywe negatywy w tescie | Obecne | Potwierdzony problem — w teście PLLuM 31 May, ID 7: expected „położenie, nazwa, data dodania, rozmiar", model odpowiedział rejekcyjnie | ✅ OK |

> [!IMPORTANT]
> Proporcja rejekcji w zbiorze to **~22%, nie ~35%**. To nadal powyżej zalecanego poziomu 15-20%, ale różnica jest istotna. Model PLLuM generuje tylko 2/100 (2%) niepotrzebnych rejekcji w teście, co sugeruje, że problem jest mniej poważny niż opisano.

---

### Problem 4: Zbyt Ziarnisty Kontekst RAG
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Opis problemu | Single-criterion chunking | RAG indeksuje **pełne story-level chunki** (widoczne w testach — każdy chunk w `rag_hits` zawiera pełną historyjkę + wszystkie kryteria) | ❌ **NIEAKTUALNY** |
| FAISS zwraca poszatkowane puzzle | Tak napisano | Chunki w PLLuM 31 May zawierają pełne historyjki z 3 kryteriami każdy | ❌ **BŁĄD** |

> [!WARNING]
> Problem 4 jest **nieaktualny**. Dane z testów (np. PLLuM 31 May, ID 1, `chunk_text`) jednoznacznie pokazują, że indeksowane są **pełne historyjki ze wszystkimi kryteriami akceptacji**, nie pojedyncze kryteria. Problem został już rozwiązany na etapie `build_index`.

---

### Problem 5: Eksplozja Duplikatów QA
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Opis `pobierz_fragmenty_z_json` | Fragment per kryterium | **Poprawnie** — kod w [gen_qa.py L131-133](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L131-L133) tworzy osobny fragment per kryterium, dołączając user story | ✅ OK |
| Deduplikacja Jaccard | Próg 0.75 | Poprawnie — [delete_duplitactes.py L21](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py#L21): `PROG_JACCARD = 0.75` | ✅ OK |

---

### Problem 6: Błędy Parser'a QA i Dryf Schematu
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Parser regex | Opisany jako podatny na awarie | **Potwierdzony** — regex w [gen_qa.py L462-464](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L462-L464) jest elastyczny ale potencjalnie niestabilny | ✅ OK |
| Filtr „Pytanie w Odpowiedzi" | Opisany jako potrzebny | **Już zaimplementowany** w [oczysc_i_waliduj_odpowiedz](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L331-L336) (sprawdza słowo „pytanie" w odpowiedzi) | ⚠️ Rozwiązanie częściowo wdrożone |

---

### Problem 7: Ekstrapolacje i Nadinterpretacje
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Brak blokady ekstrapolacji | Tak napisano | Prompt w [gen_qa.py L182](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L180-L185) **zawiera** regułę: „Kategorycznie zabrania się wymyślania/halucynowania reguł, zachowań systemu..." | ❌ **NIEAKTUALNY** |

> [!NOTE]
> Problem 7 jest merytorycznie ważny, ale twierdzenie o „braku restrykcji dotyczących ekstrapolacji" jest fałszywe. Kod gen_qa.py w liniach 180-185 zawiera jawny zakaz halucynacji i ekstrapolacji. Problem polega raczej na tym, że model (gpt-4o-mini) nie zawsze przestrzega tej instrukcji.

---

### Problem 8: Stylistyka i Meta-Referencje
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Brak zakazu meta-referencji | Tak napisano | **FAŁSZ** — [gen_qa.py L200-203](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L200-L203) zawiera jawny zakaz + [oczysc_i_waliduj_odpowiedz](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L353-L381) usuwa automatycznie slop-phrases | ❌ **NIEAKTUALNY** |

> [!NOTE]
> Kod posiada zarówno instrukcję anti-slop w prompcie (linie 200-203), jak i programowy filtr regex usuwający ~7 typów fraz wprowadzających (linie 353-381). Rozwiązanie sugerowane w dokumencie (wdrożenie K-02 Anti-Slop) **jest już zaimplementowane**.

---

### Problem 9: Brak Multi-turn i Wrażliwość na Szablony
| Aspekt | W dokumencie | Stan faktyczny | Werdykt |
|:---|:---|:---|:---|
| Architektura single-turn | Poprawnie opisana | ✅ Struktura danych jest faktycznie jednoturowa | ✅ OK |
| Brak augmentacji szablonów | Poprawnie opisana | ✅ Identyczny szablon dla każdej próbki | ✅ OK |

---

## 📋 Podsumowanie Nieścisłości

| # | Problem | Typ Nieścisłości | Opis |
|:--|:---|:---|:---|
| 1 | Szum i Slogany | ❌ Błąd faktyczny | Model to `gpt-4o-mini`, nie `gpt-3.5-turbo`. Anty-wzorce już istnieją. |
| 2 | Sztywny Sędzia | ⚠️ Nieaktualny przykład | Przykład Q32 z oceną 2/5 nie odpowiada danym z 28 maja (4/5) |
| 3 | False Refusal | ❌ Zawyżona metryka | Realna proporcja rejekcji to ~22%, nie ~35% |
| 4 | Zbyt Ziarnisty RAG | ❌ Nieaktualny | RAG indeksuje pełne story-level chunki, nie single-criterion |
| 7 | Ekstrapolacje | ❌ Nieaktualny | Blokada ekstrapolacji istnieje w prompcie (linie 180-185) |
| 8 | Meta-Referencje | ❌ Nieaktualny | Anti-slop jest zaimplementowany (prompt + filtr regex) |
| — | Status Quo | ❌ Brak aktualizacji | Brak odniesień do najnowszych testów (28 May, 31 May) |
| — | Recall@5 = 96% | ❌ Niepotwierdzona | Metryka nie istnieje w plikach testowych |

### Poprawne obserwacje (bez zmian):
- **Problem 5** (duplikaty QA) — merytorycznie poprawny
- **Problem 6** (parser) — poprawny, częściowo zaadresowany
- **Problem 9** (multi-turn) — w pełni poprawny

---

## 📊 Najnowsze Zaktualizowane Metryki

### EuroLLM-9B (28 maja 2026)
| Metryka | Wartość |
|:---|:---|
| Średnia sim. cosinusowe | 0.9462 |
| RAG Precision@K | 90.0% |
| RAG Hits | 90/100 |
| Reranker | polish-reranker-roberta-v3 |
| Ocena sędziowska (GPT-4o-mini) | **4.30 / 5.00** |
| Wysoka jakość ≥4 | **82.0%** |
| Sprzeczności faktograficzne | **10.0%** (5/50) |

### PLLuM-8B (31 maja 2026)
| Metryka | Wartość |
|:---|:---|
| Średnia sim. cosinusowe | **0.9522** |
| RAG Precision@K | **93.0%** |
| RAG Hits | 93/100 |
| Top-K retriever | 5 (bez rerankera) |
| Ewaluacja sędziowska | **Brak ewaluacji LLM-Judge** |

> [!TIP]
> PLLuM-8B osiąga **wyższe** similarity score (0.9522 vs 0.9462) i **wyższą** RAG precision (93% vs 90%) niż EuroLLM-9B, mimo braku rerankera. Sugeruje to, że baza modelu PLLuM jest lepiej dostosowana do polskiego języka.
