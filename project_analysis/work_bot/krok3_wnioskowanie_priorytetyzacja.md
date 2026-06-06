# Krok 3: Wnioskowanie i Priorytetyzacja — Plan Optymalizacji Projektu MGR_2026

Ten dokument przedstawia uszeregowany według wskaźnika **ROI (Return on Investment)** plan poprawy jakości danych oraz optymalizacji procesu treningu modeli. Każda propozycja zawiera uzasadnienie techniczne, odniesienia do konkretnych plików i skryptów oraz przewidywany wpływ na jakość.

---

## 📊 Zbiorcza Tabela Propozycji (Uporządkowana po ROI)

| Priorytet | Propozycja | Obszar | Wpływ | Koszt | ROI | Powiązane Pliki / Skrypty |
|:---:|:---|:---|:---:|:---:|:---:|:---|
| **1** | **Uruchomienie LLM-Judge dla testu PLLuM-8B** | Ewaluacja | Wysoki | Minimalny | **Krytyczny** | [test_model_uokik_rag.py](file:///d:/MGR_2026/model_training/pllum_new/test_model_uokik_rag.py) |
| **2** | **Programowe wymuszenie min. 3 kryteriów akceptacji** | Kod (`2.requirements`) | Średni | Minimalny | **Bardzo Wysoki** | [generate_req.py L326](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L326) |
| **3** | **Poprawa parsera QA o tag "Odpowiedź:"** | Kod (`3.Qa`) | Średni | Minimalny | **Bardzo Wysoki** | [gen_qa.py L334](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L334) |
| **4** | **Wdrożenie walidatora fałszywych odmów (False Refusals)** | Algorytmika (`3.Qa`) | Wysoki | Średni | **Wysoki** | [gen_qa.py L188-198](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L188-L198) |
| **5** | **Ujednolicenie zbioru ZAKAZANE między etapami** | Konfiguracja | Średni | Niski | **Wysoki** | [generate_req.py L36](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L36), [gen_qa.py L384](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L384) |
| **6** | **Optymalizacja wag rejekcji w funkcji straty (Finetuning)** | Trening | Średni/Wysoki | Średni | **Średni** | [finetune_uokik.py](file:///d:/MGR_2026/model_training/pllum_new/finetune_uokik.py), [finetune.py](file:///d:/MGR_2026/model_training/eurollm_new/finetune.py) |
| **7** | **Strojenie hiperparametrów LoRA i LR** | Trening | Średni | Średni | **Średni** | [finetune_uokik.py](file:///d:/MGR_2026/model_training/pllum_new/finetune_uokik.py) |
| **8** | **Semantyczna deduplikacja QA (Embeddings)** | Algorytmika (`3.Qa`) | Średni/Wysoki | Średni | **Średni** | [delete_duplitactes.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py) |
| **9** | **Wdrożenie Structured Outputs (JSON Schema)** | Kod (`3.Qa`) | Średni | Niski/Średni | **Średni** | [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) |
| **10** | **Augmentacja o konwersacje wieloturowe (Multi-Turn)** | Dataset | Wysoki | Wysoki | **Niski** | [create_dataset.py](file:///d:/MGR_2026/x_Dastaset_pipeline/4.dataset/create_dataset.py) |

---

## 🔍 Szczegółowy Opis Propozycji

### 1. Uruchomienie LLM-Judge dla testu PLLuM-8B
* **Problem:** Wyniki testu PLLuM z 31 maja (`test_uokik_rag_20260531_154702.json`) wykazują doskonałe wskaźniki podobieństwa (0.9522) i trafności RAG (93%), ale nie posiadają raportu oceny sędziowskiej LLM-Judge (GPT-4o-mini). Nie wiemy, czy poprawa w metrykach leksykalnych przekłada się na logiczną jakość odpowiedzi.
* **Rozwiązanie:** Uruchomienie skryptu ewaluacyjnego (sędziego LLM) na pliku testowym PLLuM.
* **Uzasadnienie techniczne:** Pozwala to na rzetelne, bezpośrednie porównanie PLLuM-8B z EuroLLM-9B (który ma ocenę 4.30/5.00 i 82% wysokiej jakości). Bez tego działamy po omacku.
* **Koszt:** Minimalny (uruchomienie gotowego skryptu).

### 2. Programowe wymuszenie min. 3 kryteriów akceptacji
* **Problem:** Prompt w [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L185) wymaga minimum 3 kryteriów na historię użytkownika, natomiast funkcja walidująca [waliduj_wymaganie](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L326) przepuszcza rekordy mające zaledwie 1 kryterium (`len(...) < 1`).
* **Rozwiązanie:** Zmiana warunku w kodzie na `len(wymaganie["kryteria_akceptacji"]) < 3`.
* **Uzasadnienie techniczne:** Gwarantuje to, że każda próbka w dacie treningowej będzie odpowiednio bogata merytorycznie i zgodna ze standardem inżynierii wymagań, eliminując ubogie w treść przykłady.
* **Koszt:** Minimalny (zmiana operatora `< 1` na `< 3` w jednej linii kodu).

### 3. Poprawa parsera QA o tag "Odpowiedź:"
* **Problem:** Zgodnie z [qa_wymagania_funkcjonalne.md L105](file:///d:/MGR_2026/project_analysis/definitions/qa_wymagania_funkcjonalne.md#L105) parser powinien eliminować tagi wycieku typu `Odpowiedź:`. Jednak w kodzie [gen_qa.py L334](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L334) weryfikowane są wyłącznie warianty słowa `pytanie`.
* **Rozwiązanie:** Dodanie sprawdzenia występowania słów `odpowiedź`, `odpowiedz:` w funkcji oczyszczającej odpowiedź referencyjną.
* **Uzasadnienie techniczne:** Uniknięcie sytuacji, w której model podczas fine-tuningu uczy się powtarzać tagi strukturalne generatora (np. "Odpowiedź: System reaguje...").
* **Koszt:** Minimalny (dodanie jednego warunku logicznego).

### 4. Wdrożenie walidatora fałszywych odmów (False Refusals)
* **Problem:** Około 22% wygenerowanego datasetu stanowią pytania rejekcyjne (reakcja na brak informacji). Wykryto jednak błędy generatora (np. [raport_jakosci_logicznej.md L79](file:///d:/MGR_2026/project_analysis/raport_jakosci_logicznej.md#L79)), gdzie pytanie rejekcyjne zawiera słowa kluczowe wprost obecne w kontekście źródłowym. Prowadzi to do uczenia modelu odmawiania odpowiedzi na poprawne zapytania.
* **Rozwiązanie:** Implementacja prostego filtra w `gen_qa.py`, który odrzuca parę rejekcyjną, jeśli jej słowa kluczowe (po usunięciu stopwords) wykazują wysoki stopień pokrycia z tekstem kontekstu, wymuszając regenerację tej próbki.
* **Uzasadnienie techniczne:** Chroni to model przed nadmierną ostrożnością (False Refusal), która została zidentyfikowana w testach PLLuM (np. ID 7, gdzie model bezpodstawnie odmówił odpowiedzi).
* **Koszt:** Średni (wymaga napisania prostej funkcji porównującej tokeny słów kluczowych).

### 5. Ujednolicenie zbioru słów ZAKAZANE między etapami
* **Problem:** W etapie generowania wymagań model jest chroniony przed ~60 terminami technicznymi i kontraktowymi (np. *docker, react, html, postgres*), natomiast w etapie QA lista `ZAKAZANE` w [gen_qa.py L384](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L384) zawiera zaledwie 14 terminów. Stwarza to ryzyko, że generator pytań/odpowiedzi wprowadzi zakazane słowa (halucynacja implementacyjna).
* **Rozwiązanie:** Zsynchronizowanie listy słów zakazanych w `gen_qa.py` z pełną listą z `generate_req.py`.
* **Uzasadnienie techniczne:** Spójność reguł agnostyczności technologicznej na każdym etapie przetwarzania danych.
* **Koszt:** Niski (kopiowanie definicji zbioru).

### 6. Optymalizacja wag rejekcji w funkcji straty (Finetuning)
* **Problem:** Duży udział rejekcji w zbiorze (21.9%) i powtarzalność fraz odmowy (*"Dostarczone wymagania funkcjonalne nie precyzują..."*) sprawia, że model podczas tradycyjnego fine-tuningu może silnie faworyzować wyjście odmowne przy najmniejszej niepewności.
* **Rozwiązanie:** Zmiana wagowania strat (loss weighting) lub maskowanie tokenów odpowiedzi rejekcyjnych w skryptach treningowych (np. `finetune_uokik.py`). Możemy zmniejszyć wagę gradientów płynących z próbek odmownych (np. mnożnik 0.5 dla strat na rejekcjach).
* **Uzasadnienie techniczne:** Pozwala to zachować w bazie przykłady negatywne, ale osłabić ich wpływ na "tłumienie" chęci udzielania odpowiedzi przez model na pytania graniczne.
* **Koszt:** Średni (wymaga modyfikacji pętli treningowej lub customowego Data Collator'a).

### 7. Strojenie hiperparametrów LoRA i LR
* **Problem:** Aktualna konfiguracja (`r=16, alpha=32, lr=2e-4`) jest standardowym szablonem. Dla modeli już dopasowanych instrukcyjnie (PLLuM-Instruct, EuroLLM-Instruct) wysoki współczynnik uczenia (`2e-4`) na relatywnie małym zbiorze specjalistycznym może powodować szybkie zapominanie ogólnych zdolności konwersacyjnych i sztywne dopasowanie do szablonu.
* **Rozwiązanie:** 
  - Przetestowanie wyższej rangi LoRA (`r=32, alpha=64`) dla lepszej reprezentacji wiedzy dziedzinowej.
  - Obniżenie `learning_rate` do `5e-5` lub `1e-4` z jednoczesnym wydłużeniem rozgrzewki (warmup ratio do 0.1).
* **Uzasadnienie techniczne:** Łagodniejszy trening zapobiega "zepsuciu" naturalnej polszczyzny modeli bazowych i zmniejsza podatność na powtarzanie slopu.
* **Koszt:** Średni (wymaga uruchomienia dodatkowych prób treningowych).

### 8. Semantyczna deduplikacja QA (Embeddings)
* **Problem:** Obecny algorytm opiera się na indeksie Jaccarda ([delete_duplitactes.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py)), który mierzy przecięcie zbiorów słów. Dwa pytania o identycznym znaczeniu logicznym, ale sformułowane za pomocą synonimów, mają zerowy indeks Jaccarda i nie zostaną usunięte.
* **Rozwiązanie:** Zastąpienie porównania słów kluczowych obliczaniem odległości cosinusowej na embeddingach wektorowych przy użyciu lekkiego modelu, np. `sdadas/mmlw-retrieval-roberta-large` lub OpenAI Embeddings.
* **Uzasadnienie techniczne:** Wykrywanie duplikatów na poziomie semantycznym, a nie czysto leksykalnym. Zwiększy to unikalność pytań w zbiorze treningowym.
* **Koszt:** Średni (wymaga pobrania biblioteki do osadzania wektorowego lub wywołań API).

### 9. Wdrożenie Structured Outputs (JSON Schema)
* **Problem:** Generowanie par QA opiera się na parsowaniu tekstu wyjściowego z LLM za pomocą wyrażeń regularnych. Jest to podatne na uszkodzenia w przypadku drobnych zmian formatowania przez model.
* **Rozwiązanie:** Wykorzystanie trybu `response_format={"type": "json_object"}` lub wymuszenia struktury Pydantic w wywołaniach API OpenAI.
* **Uzasadnienie techniczne:** 100% gwarancja stabilności struktury danych bez konieczności obsługi błędów parsowania.
* **Koszt:** Niski/Średni.

### 10. Augmentacja o konwersacje wieloturowe (Multi-Turn)
* **Problem:** Dataset składa się wyłącznie z par pojedynczego pytania i odpowiedzi (Single-Turn). Model w realnym zastosowaniu analitycznym nie będzie potrafił utrzymać kontekstu rozmowy (np. gdy użytkownik zada pytanie doprecyzowujące: *"A co jeśli warunek ten nie zostanie spełniony?"*).
* **Rozwiązanie:** Wygenerowanie dodatkowych próbek, gdzie po pierwszej poprawnej odpowiedzi następuje logiczne pytanie uzupełniające od użytkownika i kolejna odpowiedź.
* **Uzasadnienie techniczne:** Przygotowanie modelu do roli asystenta konwersacyjnego, a nie tylko jednorazowej wyszukiwarki QA.
* **Koszt:** Wysoki (wymaga gruntownej przebudowy logiki generowania w `gen_qa.py` i kompilacji w `create_dataset.py`).
