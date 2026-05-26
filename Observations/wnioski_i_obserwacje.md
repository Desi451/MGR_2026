# Obserwacje i Wnioski Analityczne (RAG & Dataset Quality)

Podczas wdrożenia i ewaluacji dwuetapowego wyszukiwania hybrydowego (FAISS + BM25 + Rerank) na modelu EuroLLM-9B dla domeny `uokik`, zebraliśmy kluczowe obserwacje inżynierskie. Pokazują one fundamentalne wyzwania w budowie systemów RAG, ze szczególnym uwzględnieniem jakości datasetu testowego oraz metod ewaluacji.

---

## 1. Problem Szumu i „Głupich Pytań” w Datasecie (Dataset Noise)

Najważniejszą obserwacją dotyczącą jakości danych testowych jest obecność pytań, które nie spełniają definicji wymagań funkcjonalnych. 

### Przykład z testu (Pytanie Q1):
* **Pytanie:** *„Jakie elementy dokumentacji tworzonej w ramach realizacji zamówienia muszą zapewnić wysoką jakość?”*
* **Oczekiwana odpowiedź:** *„Dokumentacja musi być klarowna, zgodna ze standardami oraz kompletna.”*

### Wniosek analityczny:
To pytanie i odpowiedź to czyste ogólniki niefunkcjonalne (slogany biznesowe, tzw. *wishful thinking*). W rzeczywistej analizie systemowej i inżynierii wymagań to pytanie jest bezużyteczne, ponieważ:
1. **Brak logiki biznesowej:** Nie opisuje ono żadnego działania systemu, żadnego przepływu danych ani algorytmu.
2. **Masło maślane:** Zmusza model do powtarzania wyświechtanych haseł o „klarowności dokumentacji” zamiast sprawdzania konkretnych mechanizmów platformy.
3. **Zanieczyszczenie statystyk:** Takie pytania sztucznie zniekształcają statystyki RAG. Model jest karany przez sędziego za to, że zamiast napisać „klarowna”, napisał „musi cechować się klarownością”, co semantycznie oznacza dokładnie to samo, ale sędzia porównuje to z dosłownym sloganem z datasetu.

> [!TIP]
> **Rekomendacja:** Należy przeprowadzić głęboką filtrację i czyszczenie datasetu (Etap 3/4 pipeline), **usuwając pytania wygenerowane na bazie niefunkcjonalnych celów wysokiego poziomu**. Pytania testowe powinny bazować wyłącznie na konkretnych warunkach behawioralnych kryteriów akceptacji `Given-When-Then` (np. *„Co się stanie po ustawieniu liczby wyników na 0?”*), co gwarantuje weryfikację twardej wiedzy technicznej o systemie.

---

## 2. Zjawisko Sztywnego Sędziego (LLM-as-a-Judge Bias)

Ewaluacja automatyczna przy użyciu GPT-4o-mini, choć niezwykle przydatna, wykazuje tendencję do **nadmiernej rygorystyczności semantycznej (sztywności)**.

### Przykład z testu (Pytanie Q32):
* **Fakt:** Model pobrał poprawny dokument i wygenerował odpowiedź na podstawie jednego z kryteriów akceptacji (o dodawaniu nowych użytkowników w celu zarządzania treściami).
* **Błąd sędziego:** Sędzia przyznał niską ocenę **2/5**, ponieważ w polu `expected_answer` autor datasetu wpisał inne zdanie z tej samej historyjki (*„kontrolować proces publikacji”*).
* **Wniosek:** Sędzia nie ocenia realnej merytoryki wypowiedzi, lecz ślepo porównuje ją z jednym, konkretnym zdaniem kluczowym z datasetu. Zawyża to sztucznie współczynnik „konfliktów faktograficznych” (factual conflicts), które w rzeczywistości są poprawnymi odpowiedziami opartymi o właściwy kontekst.

---

## 3. Nadmierna Ostrożność i Fałszywe Odmowy (False Refusal)

Dostrojenie modelu EuroLLM (LoRA) kładzie ogromny nacisk na unikanie halucynacji w przypadku braku kontekstu (model uczy się wtedy grzecznie odmawiać). W rzadkich przypadkach prowadzi to jednak do tzw. **False Refusal**:

### Przykład z testu (Pytanie Q26):
* **Pytanie:** *„Kto jest odpowiedzialny za obsługę zgłoszenia...?”*
* **Kontekst:** W tekście źródłowym jest mowa o polu w systemie: *„osoba zajmująca się zgłoszeniem”*.
* **Reakcja modelu:** Model odpowiedział: *„Dostarczone wymagania nie określają tych informacji...”* (otrzymując ocenę **2/5**).
* **Wniosek:** Model został tak silnie ukarany za dopowiadanie faktów, że woli odmówić odpowiedzi, niż dokonać minimalnego, w 100% logicznego powiązania pojęć (że za obsługę zgłoszenia odpowiada po prostu *osoba zajmująca się zgłoszeniem*). Wskazuje to na potrzebę delikatnego złagodzenia wag rejekcji w procesie fine-tuningu, aby model nie bał się prostego wnioskowania.

---

## 4. Spektakularny Sukces Architektury Hybrydowej

Pomimo powyższych wyzwań związanych z metodologią testową, wdrożenie **Rerankera (Roberta-v3)** oraz **Wyszukiwania Hybrydowego (FAISS + BM25 + RRF)** okazało się gigantycznym krokiem naprzód:

1. **Precision@1 skoczyło do 88.0%** (aż 12% zysku netto w stosunku do bazowego FAISS, gdzie było 76.0%).
2. **Średnia ocena sędziego wzrosła do rekordowych 4.24/5.00**.
3. **Konflikty faktograficzne spadły do rekordowych 10.0%** (redukcja o 40% w stosunku do pierwszej połowy testu, gdzie wynosiły aż 18%).
4. **BM25 bezbłędnie uzupełnił FAISS** przy zapytaniach o konkretne skróty techniczne i nazwy własne, wprowadzając brakujące dotąd dokumenty bezpośrednio do Top-5, skąd Reranker z łatwością przekazał je do promptu.

Zbudowana przez nas dwuetapowa architektura jest w pełni dojrzała i stabilna produkcyjnie, stanowiąc doskonały fundament pod docelowy system.

---

## 5. Proponowane Ulepszenia i Kierunki Poprawek (Action Plan)

Aby osiągnąć absolutną precyzję oraz wyeliminować pozostałe 10% błędów w systemie RAG, proponujemy realizację następujących kroków optymalizacyjnych:

### A. Ulepszenie Generacji Datasetu (Przejście z GPT-3.5 na GPT-4o / GPT-4o-mini)
Dotychczasowe historyjki użytkownika, kryteria akceptacji oraz pary pytań-odpowiedzi na etapach `2.requirements` (`generate_req.py`) i `3.Qa` (`gen_qa.py`) były częściowo generowane przy użyciu starszego modelu `gpt-3.5-turbo`. 
* **Skutek:** Starszy model ma tendencję do generowania "sloganów" i ogólnikowych pytań niefunkcjonalnych (szumu) oraz popełnia błędy w ścisłym trzymaniu się logiki behawioralnej.
* **Rozwiązanie:** Przejście w skryptach generujących na **GPT-4o-mini** (lub pełnego **GPT-4o**). Nowe modele posiadają nieporównywalnie większą zdolność do logicznego wnioskowania i ścisłego przestrzegania instrukcji systemowych. Pozwoli to na automatyczne odfiltrowanie niefunkcjonalnych ogólników i generowanie wyłącznie pytań o wysokiej wartości technicznej (bazujących na twardych kryteriach `Given-When-Then`).

### B. Podniesienie Klasy Modelu Sędziującego (GPT-4o-mini -> GPT-4o)
Obecna ewaluacja automatyczna `evaluate_with_scale_openai.py` domyślnie korzysta z modelu `gpt-4o-mini`.
* **Problem:** Mniejszy model sędziujący ma tendencję do dosłownego (sztywnego) porównywania tekstów i nie radzi sobie z głęboką interpretacją semantyczną synonimów (stąd błędy typu *LLM Bias*).
* **Rozwiązanie:** Użycie pełnego **GPT-4o** do ostatecznych testów ewaluacyjnych. Większy model charakteryzuje się znacznie wyższą tolerancją na poprawne semantycznie parafrazy i precyzyjnie oceni, czy model odpowiedział na temat, nawet jeśli użył innych słów niż te zdefiniowane w datasecie.

### C. Wdrożenie Wyszukiwania Hybrydowego w Pełnej Skali
Zakończona pełnym sukcesem diagnostyka hybrydowa wykazała wzrost wskaźnika Recall@5 do poziomu **96%**. 
* **Rozwiązanie:** Zintegrowany w `test_model_rag.py` moduł hybrydowy (FAISS + BM25 z fuzją RRF) należy na stałe przyjąć jako bazową architekturę I etapu pobierania (Retrieval) we wszystkich testach i wdrożeniach produkcyjnych.

### D. Optymalizacja i Uszczelnienie Promptów oraz Kodu w Skryptach 2 i 3

Dogłębna analiza porównawcza aktualnego kodu w skryptach `generate_req.py` oraz `gen_qa.py` z ich rzeczywistymi outputami (`req_uokik.json`, `dataset_uokik.txt`) ujawniła pięć krytycznych wąskich gardeł, które bezpośrednio odpowiadają za powstawanie szumu w datasecie:

1. **Niewystarczalność reguły tekstowej w `generate_req.py`:**
   * **Stan obecny:** Restrykcyjna reguła negatywna (*„KATEGORYCZNIE ZABRANIA SIĘ generowania wymagań o charakterze deklaratywnym, ogólnym lub czysto biznesowym"*) **została już wdrożona** w prompcie systemowym oraz generującym skryptu `generate_req.py` (linie 86-89 oraz 193).
   * **Problem:** Pomimo jej obecności, szum **wciąż się przedostaje** do `req_uokik.json`. Przykłady: historyjki o harmonogramie kontraktowym (*„chcę określić czas realizacji etapu I i II umowy"*), o „estetycznym układzie elementów", czy deklaratywne slogany (*„jasno określony harmonogram działań"*). Żaden z tych przykładów nie opisuje przepływu funkcjonalnego systemu.
   * **Przyczyna:** Model `gpt-3.5-turbo` nie ma wystarczającej zdolności do ścisłego przestrzegania złożonych restrykcji negatywnych. Ponadto prompt zawiera wyłącznie **pozytywne przykłady** — model nie widzi wzorców tego, czego generować **nie wolno**.
   * **Optymalizacja:** Dodanie do promptu sekcji z **negatywnymi przykładami** (anti-patterns), np.: *„PRZYKŁADY ZAKAZANYCH WYMAGAŃ: ❌ 'Jako Zamawiający, chcę określić czas realizacji etapu...' — to zapis kontraktowy, nie wymaganie systemu. ❌ '...estetyczny układ elementów...' — subiektywna ocena, niefunkcjonalne."*. Dodatkowo — wdrożenie **filtra semantycznego** na poziomie kodu, odrzucającego historyjki niezawierające żadnego czasownika akcji systemowej (np. „wyświetli", „zapisze", „zwaliduje", „zablokuje").

2. **Brak szablonów pytań i mieszanie kontekstów w `gen_qa.py`:**
   * **Stan obecny:** Prompt w `gen_qa.py` próbuje wymusić precyzję opisowo (*„pytania muszą wnikać w esencję specyfikacji"*), ale nie narzuca **sztywnych szablonów lingwistycznych**. Model otrzymuje w jednym fragmencie zarówno ogólną historyjkę użytkownika, jak i konkretne kryterium akceptacji — i regularnie generuje pytania o slogan z historyjki zamiast o behawioralne kryterium.
   * **Dowód z outputu:** Na kryterium *„Mając zalogowane konto pracownika UOKiK, Gdy wybiorę język..."* model wygenerował pytanie: *„Jakie są główne cele funkcjonalne dwujęzycznej strony?"* — odpowiedź to slogan z user story, a nie twarda wiedza z kryterium.
   * **Optymalizacja:** Wprowadzenie **rygorystycznych szablonów pytań**: *„Każde pytanie merytoryczne MUSI pasować do jednego z szablonów: 'Jak system reaguje, gdy [akcja z kryterium]?', 'Co jest warunkiem koniecznym do [rezultat z kryterium]?', 'W jaki sposób system weryfikuje [walidacja z kryterium]?'. ZAKAZANE szablony: ❌ 'Jakie są cele/główne cele...', ❌ 'Jakie działania może wykonywać...'."*

3. **Eksplozja duplikatów z powodu architektury ekstrakcji w `gen_qa.py`:**
   * **Stan obecny:** Funkcja `pobierz_fragmenty_z_json` tworzy osobny fragment **per kryterium akceptacji**, ale do każdego dołącza tę samą historyjkę użytkownika. Jeśli historyjka ma 5 kryteriów, model generuje 5×4 = 20 par QA, z których wiele semantycznie się powtarza (bo model za każdym razem widzi tę samą historyjkę i generuje o niej pytanie).
   * **Dowód z outputu:** Trzy różne fragmenty (różne kryteria tej samej historyjki) wygenerowały pytania: *„Jakie są główne cele dwujęzycznej strony?"*, *„Jakie treści mają być udostępnione na dwujęzycznej stronie?"*, *„Jakie strony muszą być dwujęzyczne?"* — to semantyczne duplikaty.
   * **Optymalizacja:** Modyfikacja kodu ekstrakcji tak, aby **nie przekazywać treści ogólnego `user_story`** jako kontekstu do generowania pytań, lecz skupić się wyłącznie na kryteriach akceptacji (`acceptance_criteria`), które z natury są techniczne i behawioralne. Alternatywnie — zastosowanie schematu batch: WSZYSTKIE kryteria danej historyjki w jednym prompcie z instrukcją wygenerowania jednego unikalnego pytania per kryterium.

4. **Fałszywe pytania rejekcyjne w treningu negatywnym (`gen_qa.py`):**
   * **Stan obecny:** Prompt w `gen_qa.py` wymaga, aby 1 z 4 par QA była pytaniem negatywnym (treningiem rejekcji) — model ma odpowiedzieć *„Dostarczone wymagania nie precyzują tych informacji"*. Jednak model czasami generuje pytania rejekcyjne **o informacje, które SĄ obecne w kontekście**.
   * **Przykład:** Historyjka wprost mówi o stronie *„w języku polskim i angielskim"*, a model wygenerował: *„Jakie języki mają być obsługiwane?"* z odpowiedzią *„Dostarczone wymagania nie precyzują tych informacji"* — co jest **fałszywym negatywem**. Takie próbki uczą model docelowy odmawiać odpowiedzi na pytania, na które powinien odpowiedzieć, pogłębiając problem False Refusal opisany w punkcie 3.
   * **Optymalizacja:** Dodanie do promptu jawnej reguły walidacji: *„PRZED wygenerowaniem pytania rejekcyjnego, zweryfikuj czy odpowiedź na to pytanie NIE znajduje się w podanym fragmencie. Jeśli jakikolwiek element kontekstu odpowiada na pytanie — NIE MOŻE ono być pytaniem rejekcyjnym."*

5. **Brak negatywnych przykładów (anti-patterns) w obu promptach:**
   * **Stan obecny:** Zarówno `generate_req.py`, jak i `gen_qa.py` pokazują modelowi wyłącznie **prawidłowe wzorce** (pozytywne przykłady). Model nie widzi, czego generować nie wolno, i nie ma mechanizmu korygowania najczęstszych błędów.
   * **Optymalizacja:** Dodanie do obu promptów sekcji z 2-3 **negatywnymi przykładami**, wyraźnie oznaczonymi jako zakazane wzorce (np. pytanie o cele zamiast o zachowanie systemu, odpowiedź-slogan zamiast merytorycznej informacji z kryterium). Modele klasy GPT-4o znacznie lepiej uczą się z par pozytyw/negatyw niż z samych pozytywów.
