# Plan Optymalizacji Datasetu RAG (Fine-Tuning QLoRA)

## Cel
Celem optymalizacji jest przekształcenie obecnego zbioru `dataset_opieka_rag.jsonl` (oraz pozostałych, jak `rynek` i `uokik`) w profesjonalny, "produkcyjny" zbiór danych gotowy do treningu modeli instrucyjnych (LLaMA-3 / Mistral / PLLuM) o wielkości 8-11B parametrów w architekturze RAG.

Obecny zbiór jest dobry, ponieważ wstawia wytyczne i kontekst do zapytania, jednak ma pewne strukturalne i stylistyczne niedoskonałości, które mogą powodować "zmyślanie" (halucynacje) i nadmierną wielomówność modelu.

---

## 3 Główne Filary Optymalizacji

### 1. Wydzielenie rygorystycznej Roli "System"
**Stan obecny:** 
Instrukcje dotyczące zachowania modelu (jeśli w ogóle są) znajdują się w roli `user` lub model jest skazany na "domyślanie się" swojego zadania na podstawie samego bloku `Kontekst: ... Pytanie: ...`.

**Rozwiązanie:** 
Każdy wpis JSONL otrzyma na samym początku jawną wiadomość systemową:
```json
{"role": "system", "content": "Jesteś precyzyjnym asystentem systemowym. Twoim zadaniem jest odpowiadanie na pytania użytkownika opierając się WYŁĄCZNIE na dostarczonym kontekście dokumentacji. Odpowiadaj zwięźle. Jeśli w kontekście brakuje informacji niezbędnych do odpowiedzi, napisz dokładnie: 'Brak takich informacji w dostarczonym kontekście.'"}
```

**Dlaczego to robimy?**
W formacie ChatML uczy to model, że jego "osobowość" (persona) jest analityczna i rygorystyczna. Prompty systemowe w treningu są kluczowe, aby ograniczyć zachowania "chit-chat" (luźnej pogawędki) bazowego modelu i skupić go na zadaniu ekstrakcji wiedzy z kontekstu.

### 2. Implementacja zjawiska "Negative Examples" (Refusal Training)
**Stan obecny:** 
100% zapytań w datasecie zawiera pełen, poprawny kontekst pozwalający na jednoznaczną odpowiedź. Model podczas treningu **nigdy** nie trafia na sytuację, w której "nie wie". Przez to uczy się, że *zawsze musi odpowiedzieć*, więc gdy wyszukiwarka RAG na produkcji rzuci mu nieodpowiedni lub pusty dokument, model użyje "wiedzy z kosmosu" (swoich wag bazowych), by i tak wygenerować odpowiedź.

**Rozwiązanie:** 
Skrypt weźmie ~10-15% (np. 300) losowych próbek. Całkowicie podmieni w nich `Pytanie` na pytanie wzięte z zupełnie innej historyjki użytkownika. Następnie nadpisze `Odpowiedź` asystenta jako `"Brak takich informacji w dostarczonym kontekście."`

**Dlaczego to robimy?**
Jest to absolutnie najważniejsza rzecz w datasecie RAG. Uczymy w ten sposób model słowa "Nie wiem, nie ma tego w tekście", co jest kluczowe w systemach medycznych/uratunkowych/uokik, gdzie halucynacja (wymyślenie zmyślonej funkcjonalności np. SEOD) to błąd krytyczny.

### 3. Redukcja "Echa" (Czyszczenie stylu odpowiedzi)
**Stan obecny:** 
Ponieważ oryginalne dane generowało API (GPT-4 / GPT-3.5), odpowiedzi mają "roboci" styl. 
*Przykład:* 
**Pytanie:** *"Dlaczego informacja o statusie licencji jest istotna na liście dostępnych aplikacji i modułów?"*
**Odpowiedź:** *"Informacja o statusie licencji jest istotna, ponieważ pozwala na monitorowanie legalności... "*

**Rozwiązanie:** 
Skrypt użyje prostych mechanizmów językowych i heurystyk, aby usunąć pierwsze 5-10 słów, jeśli są one powtórzeniem pytania.
*Po optymalizacji:*
**Odpowiedź:** *"Pozwala na monitorowanie legalności..."*

**Dlaczego to robimy?**
Po pierwsze, redukujemy zużycie tokenów (przyspieszamy inferencję i obniżamy koszty podczas korzystania z modelu). Po drugie, modele instrucyjne nowej generacji są cenione za zwięzłość, a powtarzanie pytań obniża odczuwalną inteligencję systemu.

---

## Podsumowanie i Kolejne Kroki
Wykonanie tego planu sprawi, że dataset `dataset_opieka_rag.jsonl` zamieni się ze zwykłej bazy QA w zaawansowany dataset RAG-Instruct, stymulujący tzw. uczenie In-Context. 

**Procedura wdrożenia:**
1. Stworzenie skryptu Python (`optimize_rag_dataset.py`).
2. Przetworzenie plików w folderze `jsonl_with_context`.
3. Wygenerowanie nowych zestawów treningowych `_optimized.jsonl`.
4. Uruchomienie procedury QLoRA.
