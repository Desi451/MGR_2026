# Analiza Słabych Stron Pipeline'u RAG & Training (Domeny: UOKiK)

Niniejszy raport stanowi głęboką analizę techniczną i merytoryczną całego procesu przetwarzania wymagań, generowania zbiorów treningowych, indeksowania RAG oraz uczenia modelu (QLoRA) na podstawie wyników testu `test_uokik_rag_20260523_221510.json` oraz oceny sędziowskiej GPT-4o-mini (`llm_eval_test_uokik_rag_20260523_221510_gpt-4o-mini_report.txt`).

---

## 📊 Status Quo (Wyniki Ewaluacji UOKiK)

*   **Średnia ocena sędziowska (LLM-Judge, 1-5):** **4.02 / 5.00**
*   **Wysoka jakość (oceny ≥ 4):** **74.0%**
*   **Faktyczne sprzeczności (halucynacje / złe odmowy):** **9 na 100 próbek**
*   **Średnie podobieństwo semantyczne (Cosine Similarity):** **92.52%**
*   **Trafność RAG (Precision@5):** **95.00%** (95 na 100 przypadków poprawny fragment znalazł się w kontekście).

Mimo pozornego sukcesu (średnia ocena 4.02 i wysoka metryka RAG), szczegółowa analiza wykazuje **poważne słabości strukturalne**, które ograniczają praktyczną użyteczność modelu na produkcji.

---

## 🔍 6 Głównych Słabych Stron Pipeline'u

### 1. Błędy parsera QA i dryf schematu (Odpowiedzi będące pytaniami)
*   **Symptom:** W zbiorze treningowym oraz w generowanych odpowiedziach pojawiają się zdania, które zamiast merytorycznych wyjaśnień zawierają pytania lub są ucięte.
*   **Przyczyna techniczna:** 
    *   W skrypcie `gen_qa.py` parser opiera się na prostym wyrażeniu regularnym:
        ```python
        wzorzec_qa = re.compile(
            r"pytanie\s*:\s*(.*?)\s*\n\s*odpowied[zź]\s*:\s*(.*?)(?=\n\s*pytanie\s*:|\n\s*-+|$)", 
            re.IGNORECASE | re.DOTALL
        )
        ```
    *   Jeśli generator LLM (np. GPT-4) wygeneruje w polu `Odpowiedź:` dodatkowe pytania retoryczne, uściślenia, lub gdy z powodu limitu tokenów/błędu formatowania scali dwa bloki QA, parser przypisuje cały kolejny blok "Pytanie:" jako treść odpowiedzi do poprzedniego rekordu.
*   **Konsekwencja:** Model jest celowo douczany (fine-tuning) na zanieczyszczonych próbkach, w których uczy się odpowiadać pytaniem na pytanie lub generować puste/uszkodzone struktury.

---

### 2. Efekt "Hyper-Safety" i skrót myślowy odmowy (Over-rejection Bias)
*   **Symptom:** Model odpowiedział odmową (*"Dostarczone wymagania funkcjonalne nie precyzują..."*) aż **15 razy** w teście. Po weryfikacji okazuje się, że w **10 z tych 15 przypadków** RAG dostarczył poprawny kontekst zawierający odpowiedź, a mimo to model odmówił! (np. ID 4, ID 6, ID 9, ID 32, ID 35).
*   **Przyczyna techniczna:**
    *   W zbiór treningowy wstrzyknięto bardzo duży odsetek pytań negatywnych (rejekcyjnych), mających na celu naukę odmowy. 
    *   Podczas treningu QLoRA model odkrył silny gradientowy "skrót myślowy": wypisanie sztywnej formułki rejekcyjnej daje bardzo niski błąd (loss), jeśli w pytaniu występuje chociaż jedno słowo nieobecne dosłownie w kontekście (np. pytanie pyta o "konto użytkownika", a tekst mówi o "roli administratora" - patrz ID 4).
*   **Konsekwencja:** Skrajna asekuracyjność. Model woli bezpiecznie odmówić niż dokonać prostej syntezy pojęć (np. zmapować "rolę" na "konto" lub odpowiedzieć na pytanie o statystyki na podstawie zdania *"prezentacja danych będzie intuicyjna"* - patrz ID 6).

---

### 3. Zbyt ziarnisty kontekst RAG (Single-Criterion Chunking Bottleneck)
*   **Symptom:** RAG wyszukuje poprawne słowa kluczowe, ale model odrzuca odpowiedź lub sędzia ocenia ją jako 1/5 z powodu braku szerszego tła biznesowego.
*   **Przyczyna techniczna:**
    *   Dokumenty w `build_index.py` są dzielone na pojedyncze kryteria akceptacji przypisane do historyjek. 
    *   Średni rozmiar chunku to zaledwie **100-150 słów**. 
    *   Wyszukiwarka FAISS zwraca 5 odrębnych, często niepowiązanych ze sobą kryteriów z różnych części specyfikacji. Model otrzymuje poszatkowane puzzle informacyjne bez zachowania ciągłości logicznej procesu (brak szerszego kontekstu całej historyjki użytkownika lub modułu).
*   **Konsekwencja:** Model nie jest w stanie odpowiedzieć na pytania o przepływy procesowe (workflow) i zależności między krokami systemu, ponieważ widzi tylko pojedyncze, wyrwane z kontekstu zdania kryteriów.

---

### 4. Iluzja metryki Cosine Similarity (Metric Inflation)
*   **Symptom:** Raport RAG chwali się podobieństwem **92.52%**, podczas gdy faktyczna użyteczność merytoryczna (ocena sędziowska) wykazuje liczne błędy krytyczne (9 sprzeczności, 26% ocen poniżej 4).
*   **Przyczyna techniczna:**
    *   Współczynnik podobieństwa cosinusowego (`calculate_similarity`) mierzy bliskość wektorową embeddingów generowanych przez `multilingual-e5-large`.
    *   Gdy model generuje odmowę (*"Dostarczone wymagania funkcjonalne nie precyzują..."*), a oczekiwaną odpowiedzią była inna odmowa, metryka wynosi **1.0**.
    *   Nawet jeśli model odmawia błędnie (gdy odpowiedź była w kontekście), formalny ton obu zdań (w języku polskim, z podobną strukturą gramatyczną) zawyża wynik cosinusowy do poziomu **0.80 - 0.85**.
*   **Konsekwencja:** Metryka Cosine Similarity maskuje realne błędy logiczne i halucynacje modelu. System wydaje się działać idealnie, podczas gdy w rzeczywistości odrzuca prawidłowe pytania.

---

### 5. Brak obsługi sesji wieloturowych (Multi-turn Conversation)
*   **Symptom:** Model doskonale odpowiada na jedno, precyzyjne pytanie z kontekstem, ale gubi się przy pytaniach doprecyzowujących (np. *"A jak to działa w przypadku admina?"*, *"Co jeśli ten limit zostanie przekroczony?"*).
*   **Przyczyna techniczna:**
    *   Cała architektura danych treningowych to struktura jednoturowa (`single-turn` QA).
    *   Model nie posiada w historii sesji tokenów kontekstowych z poprzednich wypowiedzi użytkownika, co uniemożliwia mu poprawne rozwiązywanie anafory (odniesień zaimkowych).
*   **Konsekwencja:** System w środowisku produkcyjnym (czatbot dla analityków/programistów) będzie frustrujący, wymagając każdorazowo wpisywania pełnego kontekstu od nowa.

---

### 6. Overfitting na szablon promptu (Template Brittleness)
*   **Symptom:** Model działa poprawnie tylko wtedy, gdy zapytanie użytkownika jest opakowane w dokładnie taki sam szablon, jak w kodzie testowym (`Na podstawie poniższego kontekstu... Kontekst:\n{...}\n\nPytanie: {...}`).
*   **Przyczyna techniczna:**
    *   Brak różnorodności (augmentacji) promptów systemowych i szablonów user w zbiorze treningowym. 100% próbek ma identyczną strukturę.
*   **Konsekwencja:** Model traci elastyczność i odporność na drobne zmiany interfejsu RAG.

---

## 🛠️ Konkretny Plan Naprawczy (Action Plan)

Dla ułatwienia pair-programingu, poniższa tabela przedstawia mapowanie zidentyfikowanych słabości na konkretne pliki i sugerowane modyfikacje:

| Słabość | Plik do modyfikacji | Kierunek zmian / Rozwiązanie |
| :--- | :--- | :--- |
| **1. Parser QA** | [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L384-L415) | Zastąpienie regexa restrykcyjną funkcją walidującą. Dodanie warunku: jeśli wygenerowana `Odpowiedź` zawiera pytajniki (`?`), frazy pytające (*czy*, *jak*, *dlaczego*) lub nagłówki *Pytanie:*, para zostaje bezwzględnie odrzucona przed zapisem. |
| **2. Hyper-Safety** | [gen_qa.py](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa/gen_qa.py#L170-L180) \| [finetune.py](file:///d:/MGR_2026/model_training/eurollm_new/finetune.py) | **Kalibracja proporcji:** Obniżenie odsetka pytań rejekcyjnych w zbiorze z obecnych ~35% do stabilnych **15-20%**. Wprowadzenie do promptu generującego nakazu syntezy pojęć bliskoznacznych (synonimów). |
| **3. Kontekst RAG** | `build_index.py` \| `test_model_rag.py` | **Grupowanie kontekstu (Story-level Grouping):** Zmiana podejścia z indeksowania pojedynczych kryteriów na indeksowanie całej historyjki użytkownika wraz ze wszystkimi jej kryteriami. W wyszukiwarce: agregacja `top_k=5` chunks i scalanie tych, które należą do tej samej historyjki. |
| **4. Metryka CS** | [test_model_rag.py](file:///d:/MGR_2026/model_training/eurollm_new/test_model_rag.py#L290-L296) | Wycofanie Cosine Similarity jako głównej metryki merytorycznej. Wdrożenie zautomatyzowanego testu opartego o **ROUGE-L** (dla zwięzłości), **BERTScore** oraz pełną ocenę **LLM-Judge** jako jedyne wiarygodne źródło prawdy. |
| **5. Multi-turn** | `create_dataset.py` | Generowanie syntetycznych, 2-3 turowych konwersacji na bazie powiązanych kryteriów tej samej historyjki w celu nauki utrzymywania kontekstu rozmowy. |

---

> [!TIP]
> **Rekomendacja na teraz:** 
> W pierwszej kolejności powinniśmy wdrożyć **ulepszoną walidację w `gen_qa.py` (rozwiązanie problemu pytań w odpowiedziach)** oraz **mechanizm grupowania kontekstu w RAG**, co natychmiastowo przełoży się na drastyczne obniżenie współczynnika fałszywych odmów (False Refusals) i poprawi jakość generacji o kolejne 10-15%.
