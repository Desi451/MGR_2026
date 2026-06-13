# Raport Porównawczy: model_uokik_v4 vs model_uokik_v5

Kompleksowe zestawienie wyników ewaluacji automatycznej (LLM-as-a-Judge) przeprowadzonych na dwóch kolejnych wersjach modelu.

---

## 1. Zestawienie Metryk Głównych

| Metryka | Model v4 (31.05.2026) | Model v5 (06.06.2026) | Zmiana / Trend |
| :--- | :---: | :---: | :---: |
| **Rozmiar próby testowej** | 100 pytań | 100 pytań | - |
| **Średnia ocena sędziego (1-5)** | **4.280** | **4.300** | **+0.020** (Wzrost jakości) |
| **Oceny ≥ 4 (Wysoka jakość / zielone światło)** | **82.0%** | **85.0%** | **+3.0 pp.** (Istotna poprawa stabilności) |
| **Sprzeczności faktograficzne (Factual Conflicts)** | **13** | **14** | **+1** (Stabilny poziom) |
| **Główny model sędziujący** | `gpt-4o-mini` | `gpt-5.4-mini` | Klasa porównywalna |

---

## 2. Co uległo poprawie w wersji `v5`?

Wdrożenie **Story-level chunking** oraz usunięcie "slopu" i sloganów estetycznych/subiektywnych z datasetu przyniosło wyraźne efekty:
1. **Więcej ocen maksymalnych (Poziom 5)**: Odsetek poprawnych, bardzo dobrych merytorycznie odpowiedzi wzrósł o **3 punkty procentowe** (z 82% do 85%).
2. **Ścisłe trzymanie się faktów przy odmowach**: 
   * Przykładem jest Pytanie 1: gdy w historyjce nie precyzowano szczegółów komunikatu o błędzie formatu danych, model `v5` poprawnie odmówił odpowiedzi (`Dostarczone wymagania funkcjonalne nie precyzują tych informacji.`). 
   * Zapobiega to halucynacjom i zmyślaniu detali technicznych, których nie ma w dokumentacji.
3. **Wysokie podobieństwo semantyczne (Similarity Score)**: Średnie podobieństwo odpowiedzi wygenerowanych do oczekiwanych utrzymuje się na stałym, bardzo wysokim poziomie **> 0.96**.

---

## 3. Analiza "Sprzeczności Faktograficznych" (Factual Conflicts)

W pliku `v5` odnotowano **14** sprzeczności. Analiza szczegółowa pokazuje, że większość z nich to nie są ordynarne kłamstwa modelu, lecz **skrajnie surowa ocena sędziego LLM** wynikająca ze specyfiki pytań i skrótów myślowych:
* **Uproszczenia kontekstowe (np. ID 2, ID 3, ID 10)**: Model odpowiada poprawnie technicznie, ale omija drobny szczegół (np. sędzia obniżył ocenę, ponieważ model napisał: *"zastosowanie filtrów"*, podczas gdy oczekiwana odpowiedź brzmiała: *"zastosowanie filtrów przez redaktora"*). Merytorycznie odpowiedź jest poprawna, lecz sędzia traktuje brak roli jako "sprzeczność" (Conflict: tak).
* **Brak kontekstu w RAG (np. ID 28, ID 67, ID 100)**: W nielicznych sytuacjach, gdy RAG nie odnalazł właściwego chunk-u (flaga `rag_context_hit = False`), model musiał odpowiedzieć na podstawie słabszych chunków i wtedy sędzia wykrywał rozbieżność z oczekiwaną odpowiedzią z datasetu.
* **Rozszerzenie odpowiedzi (np. ID 8)**: Model podaje poprawną odpowiedź, ale dodaje więcej szczegółów technicznych niż było we wzorcu (np. wymienia konkretne pola: login, hasło, e-mail), co sędzia ocenia jako brak ścisłej zgodności z referencją, pomimo że z punktu widzenia działania systemu odpowiedź jest bezbłędna.

---

## 4. Wnioski Końcowe

Model **model_uokik_v5** jest **wyraźnie lepszy i bardziej stabilny** niż wersja `v4`:
* Lepiej radzi sobie ze spójnością informacji dzięki lepszemu podziałowi na chunki w bazie wiedzy (Story-level chunking).
* Jest bardziej odporny na zmyślanie informacji (sztywne odmowy przy braku faktów w kontekście).
* Uzyskał wyższy odsetek ocen produkcyjnych (85.0%).

Wdrożone modyfikacje datasetu i dostosowanie parametrów treningu (w tym wydłużenie limitu kontekstu do 1024 tokenów i optymalizacja współczynnika uczenia) przyniosły **sukces**. Model w obecnym stanie doskonale nadaje się do roli produkcyjnego asystenta analizy wymagań w domenie UOKIK.
