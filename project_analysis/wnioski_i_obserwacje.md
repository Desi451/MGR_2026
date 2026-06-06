h# Obserwacje, Analiza Błędów i Plan Poprawy Datasetu (RAG & Dataset Quality)

Niniejszy raport stanowi zintegrowaną analizę całego procesu przetwarzania wymagań, generowania zbiorów treningowych, indeksowania RAG oraz uczenia modelu (QLoRA) dla domeny `uokik`. Dokument powstał z połączenia obserwacji technicznych, analizy słabych punktów oraz planu naprawczego na podstawie wyników testów (m.in. [test_uokik_rag_20260526_201135.json](file:///d:/MGR_2026/model_training/eurollm_new/test_results/test_uokik_rag_20260526_201135.json)) oraz ewaluacji sędziowskiej GPT-4o-mini ([llm_eval_test_uokik_rag_20260526_201135_gpt-4o-mini_report.txt](file:///d:/MGR_2026/analytics/evaluation_results/llm_eval_test_uokik_rag_20260526_201135_gpt-4o-mini_report.txt)).

---

## 📊 Status Quo (Wyniki Ewaluacji RAG)

*   **Średnia ocena sędziowska (LLM-Judge, 1-5):** **4.24 / 5.00** (wzrost z bazowego poziomu 4.02/5.00).
*   **Wysoka jakość (oceny ≥ 4):** **81.0%** (wzrost z bazowego poziomu 74.0%).
*   **Sprzeczności faktograficzne (halucynacje / złe odmowy):** **10.0%** (spadek o 40% z bazowego poziomu 18.0%).
*   **Trafność RAG (Precision@1):** **88.0%** (wzrost o 12.0% z bazowego 76.0% dzięki wdrożeniu wyszukiwania hybrydowego FAISS + BM25 + Rerank).
*   **Recall@5 w diagnostyce hybrydowej:** **96.0%** (pełna stabilność pobierania dokumentów).

Mimo sukcesu architektury hybrydowej (FAISS + BM25 + Reranker RoBERTa-v3), szczegółowa analiza wykazuje **poważne słabości strukturalne**, które ograniczają użyteczność modelu na produkcji. Poniżej przedstawiono 9 zidentyfikowanych problemów w podziale na dowód, aktualny stan oraz planowane rozwiązania.

---

## 🔍 9 Kluczowych Problemów i Plan Naprawczy

### 1. Problem Szumu i Sloganów Biznesowych w Datasecie (Dataset Noise)
*   **Problem (z dowodem):**
    Obecność pytań i oczekiwanych odpowiedzi, które nie opisują żadnego działania systemu, algorytmu ani przepływu danych. Są to niefunkcjonalne ogólniki (wishful thinking), które zniekształcają statystyki i zmuszają model do powtarzania haseł zamiast sprawdzania twardej wiedzy.
    *   *Przykład z testu (Pytanie Q1):*
        *   **Pytanie:** *„Jakie elementy dokumentacji tworzonej w ramach realizacji zamówienia muszą zapewnić wysoką jakość?”*
        *   **Oczekiwana odpowiedź:** *„Dokumentacja musi być klarowna, zgodna ze standardami oraz kompletna.”*
        *   **Wniosek:** To pytanie i odpowiedź to slogan. Model jest karany za to, że zamiast napisać „klarowna”, napisał „musi cechować się klarownością”, co semantycznie oznacza dokładnie to samo, ale różni się leksykalnie od schematu.
*   **Aktualny stan:**
    Historyjki użytkownika w [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py) oraz pary QA w [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) były generowane przy użyciu starszego modelu `gpt-3.5-turbo`. Model ten słabo radzi sobie z restrykcjami negatywnymi. Skrypt `generate_req.py` zawiera regułę *„KATEGORYCZNIE ZABRANIA SIĘ generowania wymagań o charakterze deklaratywnym...”*, lecz bez negatywnych przykładów szum wciąż się przedostaje (np. historyjki o harmonogramie kontraktowym lub „estetycznym układzie elementów”).
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  **Upgrade Silnika LLM:** Zastąpienie `gpt-3.5-turbo` modelem **GPT-4o-mini** (lub pełnym **GPT-4o**) we wszystkich skryptach generujących.
    2.  **Wdrożenie Anti-Patterns:** Dodanie do promptów sekcji z negatywnymi przykładami: *„PRZYKŁADY ZAKAZANYCH WYMAGAŃ: ❌ 'Jako Zamawiający, chcę określić czas realizacji etapu...' — to zapis kontraktowy. ❌ '...estetyczny układ...' — subiektywna ocena.”*
    3.  **Filtr Semantyczny:** Wdrożenie na poziomie kodu filtra odrzucającego wymagania niezawierające czasowników akcji systemowej (np. *wyświetli*, *zapisze*, *zwaliduje*, *zablokuje*).

---

### 2. Zjawisko Sztywnego Sędziego (LLM-as-a-Judge Bias) i Inflacja Metryki Cosine Similarity
*   **Problem (z dowodem):**
    Sędzia automatyczny wykazuje nadmierną sztywność semantyczną. Nie ocenia merytorycznej wartości wypowiedzi, lecz ślepo porównuje ją z polem `expected_answer`, co sztucznie zawyża współczynnik konfliktów faktograficznych. Z kolei metryka Cosine Similarity maskuje realne błędy logiczne i halucynacje (daje wysokie oceny 0.80-0.85 dla błędnych odmów tylko ze względu na formalny styl wypowiedzi).
    *   *Przykład z testu (Pytanie Q32):*
        *   **Kontekst:** Model pobrał poprawny dokument i wygenerował odpowiedź na podstawie kryterium akceptacji (o dodawaniu nowych użytkowników w celu zarządzania treściami).
        *   **Błąd sędziego:** Przyznano niską ocenę **2/5** (oraz status sprzeczności), ponieważ w polu `expected_answer` wpisano inne zdanie z tej samej historyjki (*„kontrolować proces publikacji”*). Odpowiedź modelu była poprawna na bazie kryteriów, lecz sędzia tego nie uwzględnił.
*   **Aktualny stan:**
    Ewaluacja w [evaluate_with_scale_openai.py](file:///d:/MGR_2026/analytics/evaluate_with_scale_openai.py) domyślnie korzysta z modelu `gpt-4o-mini`, który słabiej interpretuje synonimy. Główną metryką w [test_model_rag.py](file:///d:/MGR_2026/model_training/eurollm_new/test_model_rag.py) jest podobieństwo cosinusowe wektorów z modelu `multilingual-e5-large`.
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  **Lepszy Sędzia:** Użycie pełnego modelu **GPT-4o** do ostatecznych testów ewaluacyjnych (ma znacznie wyższą tolerancję na parafrazy).
    2.  **Zmiana Metryk:** Zastąpienie Cosine Similarity jako głównej metryki merytorycznej wskaźnikami **ROUGE-L**, **BERTScore** oraz oceną opisową LLM-Judge.

---

### 3. Zjawisko Nadmiernej Ostrożności (False Refusal) i Fałszywych Pytań Rejekcyjnych
*   **Problem (z dowodem):**
    Dostrojenie modelu (LoRA) kładzie duży nacisk na unikanie halucynacji, co prowadzi do „Hyper-Safety” – model woli bezpiecznie odmówić odpowiedzi, niż dokonać minimalnego, logicznego powiązania pojęć. Dodatkowo generator pytań tworzy fałszywe pytania rejekcyjne (pytania o fakty obecne w tekście, każąc modelowi odpowiadać odmową).
    *   *Przykład z testu (Pytanie Q26):*
        *   **Pytanie:** *„Kto jest odpowiedzialny za obsługę zgłoszenia...?”*
        *   **Kontekst:** W tekście jest mowa o rejestracji pola *„osoba zajmująca się zgłoszeniem”*.
        *   **Reakcja modelu:** Odpowiedź: *„Dostarczone wymagania nie precyzują...”* (ocena 3/5). Model bał się powiązać „obsługę zgłoszenia” z „osobą zajmującą się zgłoszeniem”.
        *   *Dowód fałszywego negatywu:* Tekst mówi o stronie *„w języku polskim i angielskim”*, a model generuje pytanie rejekcyjne *„Jakie języki mają być obsługiwane?”* z oczekiwaną odpowiedzią *„Dostarczone wymagania nie precyzują...”*. Uczy to model błędnego odmawiania odpowiedzi.
*   **Aktualny stan:**
    Zbiór treningowy zawiera wysoki odsetek pytań rejekcyjnych (~35%). W procesie QLoRA model odkrył, że wypisywanie formułek rejekcyjnych daje bardzo niski błąd (loss), jeśli w pytaniu występuje chociaż jedno słowo nieobecne dosłownie w kontekście. Skrypt [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) nie waliduje, czy odpowiedź na pytanie rejekcyjne rzeczywiście nie znajduje się w tekście.
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  **Kalibracja Proporcji:** Obniżenie udziału pytań rejekcyjnych w zbiorze treningowym do stabilnego poziomu **15-20%** (zgodnie z regułą K-03).
    2.  **Walidacja Logiczna w Kodzie:** Wdrożenie w [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) filtra sprawdzającego, czy odpowiedź na generowane pytanie rejekcyjne na pewno nie znajduje się w kontekście (np. za pomocą analizy słów kluczowych lub szybkiej weryfikacji LLM).
    3.  **Łagodzenie Fine-tuningu:** Złagodzenie wag rejekcji w procesie dostrajania LoRA.

---

### 4. Zbyt Ziarnisty Kontekst RAG (Single-Criterion Chunking Bottleneck) i Mieszanie Kontekstów (Context Bleed)
*   **Problem (z dowodem):**
    Dzielenie dokumentów na zbyt małe fragmenty (chunki po 100-150 słów) pozbawia model szerszego tła biznesowego. RAG zwraca 5 odrębnych kryteriów akceptacji z różnych części specyfikacji, co uniemożliwia modelowi wnioskowanie o przepływach procesowych (workflow) i prowadzi do halucynacji semantycznych.
    *   *Przykład z testu (Pytanie Q96):*
        *   **Problem:** Pytanie dotyczyło sortowania stopki. Model wygenerował odpowiedź o sortowaniu plików w repozytorium (nazwa, rozmiar, data), ponieważ słowo *„sortowanie”* nałożyło się semantycznie, a poszatkowane chunki nie zawierały pełnego kontekstu modułu.
*   **Aktualny stan:**
    Skrypt `build_index.py` dzieli dokumenty na pojedyncze kryteria akceptacji przypisane do historyjek. FAISS zwraca odrębne, poszatkowane puzzle informacyjne.
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  **Story-level Grouping (Grupowanie kontekstu):** Zmiana podejścia z indeksowania pojedynczych kryteriów na indeksowanie całej historyjki użytkownika wraz ze wszystkimi przynależnymi do niej kryteriami.
    2.  **Agregacja i Scalanie:** Modyfikacja wyszukiwarki RAG tak, aby pobierała `top_k=5` chunks i scalała te, które należą do tej samej historyjki użytkownika przed przekazaniem do promptu.

---

### 5. Eksplozja Duplikatów QA z powodu Architektury Ekstrakcji
*   **Problem (z dowodem):**
    Generowanie dużej liczby semantycznie identycznych par QA dla tej samej historyjki użytkownika. Zawyża to objętość zbioru, spowalnia trening i sztucznie zaburza statystyki ewaluacji.
    *   *Przykład z testu (Zbiór QA):*
        *   Trzy różne fragmenty (kryteria tej samej historyjki) wygenerowały pytania: *„Jakie są główne cele dwujęzycznej strony?”*, *„Jakie treści mają być udostępnione na dwujęzycznej stronie?”*, *„Jakie strony muszą być dwujęzyczne?”*.
*   **Aktualny stan:**
    Funkcja `pobierz_fragmenty_z_json` w [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) tworzy osobny fragment per kryterium akceptacji, ale do każdego dołącza tę samą, ogólną historyjkę użytkownika. Jeśli historyjka ma 5 kryteriów, model generuje 20 par QA, z których większość powtarza pytania o ogólne cele z historyjki.
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  **Izolacja Kryteriów:** Modyfikacja kodu tak, aby nie przekazywać treści ogólnego `user_story` jako kontekstu do generowania pytań, lecz skupić się wyłącznie na kryteriach akceptacji (`acceptance_criteria`), które są z natury techniczne.
    2.  **Podejście Batching:** Przekazywanie wszystkich kryteriów danej historyjki w jednym prompcie z instrukcją wygenerowania dokładnie jednego unikalnego pytania na kryterium.
    3.  **Deduplikacja Semantyczna:** Wdrożenie w skrypcie [delete_duplitactes.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py) sprawdzania bliskości semantycznej embeddingów i usuwanie pytań z podobieństwem powyżej 0.85.

---

### 6. Błędy Parser'a QA i Dryf Schematu
*   **Problem (z dowodem):**
    W zbiorze treningowym oraz w generowanych odpowiedziach pojawiają się zdania, które zamiast merytorycznych wyjaśnień zawierają pytania retoryczne, uściślenia lub są uszkodzonymi strukturami z połączonych bloków. Model jest celowo douczany (fine-tuning) na wadliwych próbkach.
*   **Aktualny stan:**
    Parser w [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) opiera się na wyrażeniu regularnym, które łatwo ulega awarii, gdy model LLM wygeneruje dodatkowe pytania w polu odpowiedzi lub złączy bloki QA.
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  Zastąpienie wyrażenia regularnego restrykcyjną funkcją walidującą i parsującą na poziomie kodu.
    2.  Wprowadzenie warunku: jeśli wygenerowane pole `Odpowiedź` zawiera pytajniki (`?`), frazy pytające (*czy*, *jak*, *dlaczego*) lub nagłówki typu *Pytanie:*, para QA zostaje bezwzględnie odrzucona przed zapisem do zbioru.

---

### 7. Ekstrapolacje i Nadinterpretacje w Odpowiedziach Wzorcowych (Kategoria A)
*   **Problem (z dowodem):**
    Generator pytań zadaje pytania o scenariusze, które nie są opisane w tekście, a generator odpowiedzi wymyśla rezultat. RAG słusznie odmawia odpowiedzi, za co model jest niesprawiedliwie karany niską oceną.
    *   *Przykład z testu (ID 71):*
        *   **Pytanie:** *„Co się stanie, jeśli wprowadzono niepoprawne daty?”*
        *   **Kontekst:** Mówi wyłącznie o poprawnej obsłudze dat.
        *   **Odpowiedź referencyjna (wymyślona):** *„System nie pozwoli na zapis i zwróci błąd.”*
        *   **Model RAG:** *„Dostarczone wymagania nie precyzują...”* (ocena 2/5 pomimo poprawnego zachowania).
*   **Aktualny stan:**
    Brak restrykcji dotyczących ekstrapolacji stanów nieopisanych w tekście w prompcie generującym [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py).
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  **Blokada Ekstrapolacji:** Dodanie do promptu systemowego w [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) twardej instrukcji weryfikacji: *„ZABRANIA SIĘ zadawania pytań o stany systemu, które nie są wprost opisane w kontekście. Jeśli kontekst opisuje wyłącznie ścieżki sukcesu, nie wolno zadawać pytań o ścieżki błędów. Odpowiedź musi być w 100% poparta faktami.”*

---

### 8. Stylistyka, Meta-Referencje oraz Tautologie w Odpowiedziach
*   **Problem (z dowodem):**
    Odpowiedzi referencyjne w zbiorze treningowym zawierają zwroty wprowadzające lub odnoszą się bezpośrednio do struktury dokumentu (łamana reguła K-02 Anti-Slop) albo są mechanicznym, literalnym powtórzeniem pojedynczych zdań z kryteriów akceptacji, co nie uczy modelu syntezy wiedzy ani generalizacji.
    *   *Przykład z testu (ID 53):*
        *   **Odpowiedź referencyjna:** *„Kryterium akceptacji wskazuje, że...”* (meta-referencja).
    *   *Przykład z testu (ID 18):*
        *   **Pytanie:** *„Jak system reaguje, gdy redaktor zastosuje filtry według kategorii i tagów?”*
        *   **Odpowiedź referencyjna:** *„System wyświetli tylko te treści, które odpowiadają wybranym kryteriom.”* (Dosłowne przeklejenie ogólnej frazy „wybranym kryteriom” zamiast konkretnego odniesienia do kategorii i tagów z zapytania).
*   **Aktualny stan:**
    Prompty w [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) nie zabraniają meta-referencji ani nie wymuszają lekkiej parafrazy i doprecyzowania pojęć ogólnych.
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  **Wdrożenie Reguły K-02 (Anti-Slop):** Bezpośredni zakaz używania zwrotów wprowadzających w instrukcjach generatora QA.
    2.  **Wymóg Parafrazy:** LLM-generator musi minimalnie rozwinąć odpowiedź (1-3 zdania / do 50 słów), parafrazując warunki i mapując ogólne zwroty na konkretne rzeczowniki z zapytania (np. „wybrane kategorie i tagi”).

---

### 9. Brak Obsługi Sesji Wieloturowych (Multi-turn) i Wrażliwość na Szablony Promptów
*   **Problem (z dowodem):**
    Model gubi się przy pytaniach doprecyzowujących (np. *„A jak to działa w przypadku admina?”*, *„Co jeśli ten limit zostanie przekroczony?”*), ponieważ nie posiada w historii sesji tokenów kontekstowych z poprzednich wypowiedzi. Ponadto traci elastyczność i odporność na drobne zmiany interfejsu RAG.
*   **Aktualny stan:**
    Cała architektura danych treningowych to struktura jednoturowa (`single-turn` QA) o identycznym szablonie promptu systemowego i użytkownika.
*   **Potencjalne rozwiązanie/rozwiązania:**
    1.  **Multi-turn Conversations:** Generowanie syntetycznych, 2-3 turowych konwersacji na bazie powiązanych kryteriów tej samej historyjki w celu nauki utrzymywania kontekstu rozmowy.
    2.  **Augmentacja Szablonów:** Wprowadzenie różnorodności (augmentacji) promptów systemowych i szablonów user w zbiorze treningowym (zmiany kolejności słów, różne szablony formatowania kontekstu RAG).

---

## 📅 Harmonogram i Kolejne Kroki

```mermaid
graph TD
    A[Faza 1: Ulepszenie Promptów w generate_req i gen_qa] --> B[Faza 2: Walidacja i Filtrowanie w Kodzie gen_qa]
    B --> C[Faza 3: Deduplikacja Semantyczna delete_duplitactes]
    C --> D[Faza 4: Agregacja Kryteriów w RAG build_index]
    D --> E[Faza 5: Trening QLoRA i Ewaluacja GPT-4o]
```

1.  **Faza 1 (Natychmiast):** Wdrożenie zmian w szablonach promptów w [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py) oraz [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py) (blokada ekstrapolacji, K-02 Anti-Slop, K-04 Brevity).
2.  **Faza 2 (Walidacja):** Wdrożenie filtrów semantycznych (czasowniki akcji) oraz logicznych (krzyżowa walidacja rejekcji) na poziomie kodu Pythona w skryptach generujących.
3.  **Faza 3 (Deduplikacja):** Uruchomienie poprawionego skryptu [delete_duplitactes.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/delete_duplitactes.py) z progiem semantycznym 0.85 w celu usunięcia duplikatów.
4.  **Faza 4 (Trening i Ewaluacja):** Uruchomienie pełnego treningu (QLoRA) na nowym, czystym zbiorze i ewaluacja przy użyciu silniejszego modelu sędziującego (**GPT-4o** zamiast **GPT-4o-mini**) w celu eliminacji sztywności sędziego.
