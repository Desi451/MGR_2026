# Skill: Analiza Zbiorów Treningowych (Dataset Analysis)

Niniejszy dokument opisuje umiejętność analizowania sformatowanych zbiorów danych przeznaczonych bezpośrednio do fine-tuningu modeli w formacie HuggingFace Chat Templates (JSONL).

## Cel i kontekst biznesowy
Przed uruchomieniem treningu surowe dane QA są konwertowane na pliki `.jsonl` i poddawane optymalizacji. Prawidłowy zbiór treningowy musi uczyć model dwóch kluczowych zachowań:
1. **Działanie w roli (System Prompt)**: model musi odpowiadać na bazie dostarczonych faktów i przestrzegać reguł zwięzłości.
2. **Umiejętność odmawiania (Negative Examples / Refusals)**: jeśli zapytanie użytkownika dotyczy kwestii, o których nie ma mowy w dostarczonym kontekście, model **musi** odmówić odpowiedzi zamiast halucynować. W tym celu zbiór optymalizowany powinien zawierać około 20–30% przykładów negatywnych (pytanie niedopasowane do kontekstu + standardowa formuła odmowy).

## Pliki i lokalizacja danych
Projekt zawiera dwa główne typy zbiorów danych:
- **Zbiory bazowe z kontekstem**: [dataset_*_rag.jsonl / dataset_*_with_req.jsonl](file:///d:/MGR_2026/requirement_pipeline/datasets/jsonl_with_context/) lub [d:/MGR_2026/req_pipe_fixed/jsonl_with_context/](file:///d:/MGR_2026/req_pipe_fixed/jsonl_with_context/)
- **Zbiory zoptymalizowane (z odmowami i system promptem)**: [dataset_*_optimized.jsonl](file:///d:/MGR_2026/req_pipe_fixed/jsonl_optimized/)

## Struktura pojedynczego wpisu JSONL
Wpisy są zgodne z formatem HuggingFace Chat (`messages` jako lista obiektów `role` i `content`):
```json
{
  "messages": [
    {"role": "system", "content": "[System Prompt informujący o roli i regułach]"},
    {"role": "user", "content": "Kontekst:\n[Kontekst historyjki i kryteriów]\n\nPytanie: [Pytanie]"},
    {"role": "assistant", "content": "[Odpowiedź referencyjna LUB formuła odmowy]"}
  ]
}
```

## Procedura analizy zbioru treningowego

1. **Weryfikacja ilościowa i podział na klasy**:
   - Policz całkowitą liczbę wierszy (przykładów) w pliku `.jsonl`.
   - Zidentyfikuj i policz przykłady **pozytywne** (gdzie asystent udziela odpowiedzi) oraz **negatywne** (gdzie asystent odmawia odpowiedzi na podstawie słów kluczowych typu *"Na podstawie dostarczonego kontekstu..."*).
   - Oblicz procentowy udział odmów (optymalna wartość to 20% – 30%).

2. **Analiza tokenów i długości komunikatów**:
   - Oblicz średnią, minimalną i maksymalną długość komunikatów dla roli `system`, `user` oraz `assistant`.
   - Zbyt długie wiadomości `user` mogą powodować ucinanie kontekstu podczas treningu (limit długości sekwencji `max_seq_length` wynosi zazwyczaj 2048 tokenów).
   - Sprawdź, czy odpowiedzi asystenta są zwięzłe (średnio poniżej 100 słów).

3. **Deduplikacja i pokrycie kontekstów**:
   - Policz liczbę unikalnych kontekstów występujących w pliku.
   - Oblicz wskaźnik zwielokrotnienia (downsampling rate): ile średnio pytań przypada na jeden kontekst. Zbyt wysoka liczba (np. >8) może prowadzić do overfittingu modelu na konkretnych fragmentach tekstu.

4. **Kontrola jakości językowej**:
   - Sprawdź, czy system prompt jest identyczny we wszystkich rekordach.
   - Upewnij się, czy w zoptymalizowanym pliku usunięto frazy "slop" (porównaj statystyki występowania słów "Oczywiście" przed i po optymalizacji).
   - Weryfikuj zbiór danych pod względem poprawności językowej (literówki, niepoprawna składnia zdnań)

## Narzędzia i komendy do uruchomienia
Uruchom dedykowany analizator datasetów:
```powershell
python d:\MGR_2026\commands\analyze_project.py --mode dataset
```
Lub ręczna weryfikacja losowego rekordu w Pythonie:
```python
import json
with open('d:/MGR_2026/req_pipe_fixed/jsonl_optimized/dataset_uokik_optimized.jsonl', 'r', encoding='utf-8') as f:
    first_line = json.loads(f.readline())
print(json.dumps(first_line, indent=2, ensure_ascii=False))
```

## Oczekiwane wnioski i metryki
Raport z analizy datasetu powinien porównywać zbiór bazowy z zoptymalizowanym, podając:
- Liczbę rekordów (np. 3482 w bazowym vs ~4300 w zoptymalizowanym).
- Odsetek przykładów negatywnych (refusals %).
- Średnią długość odpowiedzi asystenta.
- Weryfikację unikalności i poprawności struktury JSONL.
