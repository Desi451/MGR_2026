# Skill: Analiza Wymagań (Requirements)

Niniejszy dokument opisuje umiejętność analizowania plików wymagań (wejściowych i przetworzonych) w projekcie wdrożenia modeli LLM w architekturze RAG dla domen: opieka, rynek, uokik.

## Cel i kontekst biznesowy
Wymagania w tym projekcie pochodzą z dokumentów przetargowych (OPZ) i specyfikacji technicznych. Zostały one sparsowane i podzielone na pary:
- **Historia użytkownika (User Story)**: definiuje rolę, cel i potrzebę biznesową (np. *"Jako Zamawiający, chcę..."*).
- **Kryteria akceptacji (Acceptance Criteria)**: określają warunki weryfikacji i scenariusze testowe (np. *"Mając..., Gdy..., Wtedy..."*).

Poprawna analiza wymagań decyduje o jakości pytań i odpowiedzi (QA) wygenerowanych w kolejnych krokach. Jeśli historia użytkownika lub kryteria akceptacji są niekompletne, model uczący się na nich będzie generował błędne lub niespójne odpowiedzi.

## Pliki i lokalizacja danych
- **Format JSON (strukturyzowany)**: [req_*.json](file:///d:/MGR_2026/requirement_pipeline/requirements/)
- **Format TXT (niesparsowany/podgląd)**: [req_*.txt](file:///d:/MGR_2026/requirement_pipeline/requirements/)

## Procedura analizy wymagań

Aby dokonać pogłębionej analizy wymagań dla danej domeny:

1. **Weryfikacja wolumenu (ilościowa)**:
   - Policz liczbę wszystkich historyjek użytkownika w pliku JSON.
   - Policz sumaryczną liczbę kryteriów akceptacji.
   - Oblicz średnią, minimalną i maksymalną liczbę kryteriów akceptacji przypadającą na jedną historyjkę (typowa wartość to 1–5 kryteriów).

2. **Weryfikacja kompletności struktury**:
   - Upewnij się, czy każda historyjka posiada poprawny format: `"Jako [rola], chcę [cel], aby [korzyść]"`.
   - Sprawdź, czy kryteria akceptacji są sformułowane w konwencji BDD (Behavior-Driven Development): `"Mając [stan początkowy], Gdy [akcja], Wtedy [rezultat oczekiwany]"`.

3. **Analiza słownictwa i domenowości**:
   - Wyodrębnij najczęstsze role użytkowników występujące w historyjkach (np. *Zamawiający, Wykonawca, Administrator, Personel medyczny, Konsument*). Pozwoli to zmapować strukturę uprawnień.
   - Przeprowadź analizę częstości słów kluczowych (np. "system", "dostęp", "błąd", "opłata", "pacjent"), aby potwierdzić, że zbiór jest zdominowany przez pojęcia specyficzne dla danej domeny (np. medyczne w "opieka" lub prawne/konsumenckie w "uokik").

4. **Weryfikacja jakości technicznej JSON**:
   - Sprawdź poprawność kodowania znaków UTF-8 (szczególnie polskich znaków diakrytycznych: ą, ć, ę, ł, ń, ó, ś, ź, ż).
   - Zweryfikuj brak pustych wartości lub pól oznaczonych jako `null` bądź `""`.

## Narzędzia i komendy do uruchomienia
Możesz uruchomić wbudowany skrypt analizatora:
```powershell
python d:\MGR_2026\commands\analyze_project.py --mode requirements
```
Lub otworzyć plik bezpośrednio w Pythonie:
```python
import json
with open('d:/MGR_2026/requirement_pipeline/requirements/req_uokik.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
print(f"Liczba wymagań: {len(data)}")
```

## Oczekiwane wnioski i metryki
Wynikiem udanej analizy powinno być potwierdzenie, że zbiór wymagań jest spójny, kompletny i gotowy do syntezy pytań. Typowy raport powinien zawierać:
- Całkowitą liczbę historyjek (np. ~100–300 per domena).
- Rozkład kryteriów akceptacji.
- Listę zidentyfikowanych ról.
