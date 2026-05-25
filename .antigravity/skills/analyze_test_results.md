# Skill: Analiza Wyników Testów Modeli (Test Results & Evaluation)

Niniejszy dokument opisuje umiejętność analizowania wyników testów modeli dostrojonych w architekturze RAG na dedykowanych zbiorach testowych.

## Cel i kontekst biznesowy
Po zakończeniu dostrajania model jest poddawany ewaluacji na zbiorze testowym (np. 100 pytań). Testy są przeprowadzane w warunkach RAG: dla każdego pytania system pobiera kontekst za pomocą bazy FAISS, przekazuje go do modelu, a model generuje odpowiedź. Następnie zewnętrzny model oceniający (np. GPT-5-mini lub GPT-4o) porównuje odpowiedź generowaną z odpowiedzią oczekiwaną i wystawia ocenę podobieństwa (similarity score) w skali od 0 do 1.

Analiza tych wyników pozwala ocenić:
1. **Jakość merytoryczną**: na ile odpowiedzi modelu są zbieżne z oczekiwanymi (średni similarity score).
2. **Efektywność wyszukiwarki RAG**: precyzja wyszukiwania kontekstu (RAG precision@k, RAG hits count — czy poprawny kontekst znalazł się w top_k wynikach wyszukiwarki FAISS).
3. **Pojawianie się halucynacji**: jak często model zmyśla informacje oraz jak radzi sobie z pytaniami, dla których kontekst nie zawiera odpowiedzi (zdolność do odmawiania).

## Pliki i lokalizacja danych
Raporty z testów w formacie JSON znajdują się w folderach `test_results/` poszczególnych modeli:
- **Bielik**: [model_training/bielik/test_results/](file:///d:/MGR_2026/model_training/bielik/test_results/)
- **Bielik New**: [model_training/bielik_new/test_results/](file:///d:/MGR_2026/model_training/bielik_new/test_results/)
- **EuroLLM**: [model_training/eurollm/test_results/](file:///d:/MGR_2026/model_training/eurollm/test_results/)
- **EuroLLM New**: [model_training/eurollm_new/test_results/](file:///d:/MGR_2026/model_training/eurollm_new/test_results/)
- **PLLuM**: [model_training/PLLuM/test_results/](file:///d:/MGR_2026/model_training/PLLuM/test_results/)

Pliki mają format: `test_[domena]_[typ]_[timestamp].json`.
Wyniki z ewaluacji LLM (skala oceniania) mogą znajdować się również w folderze: [analytics/evaluation_results/](file:///d:/MGR_2026/analytics/evaluation_results/).

## Procedura analizy wyników testów

1. **Weryfikacja metryk globalnych (Metadata)**:
   - Odczytaj średni wynik podobieństwa (`avg_similarity_score`, np. 0.9388).
   - Odczytaj liczbę poprawnych trafień wyszukiwarki (`rag_hits_count` i `rag_precision_at_k`, np. 76% trafień w top-5).
   - Odczytaj liczbę przetestowanych pytań (`num_questions`).

2. **Analiza dopasowania kontekstu (RAG Context Hit Rate)**:
   - Policz, w ilu przypadkach wyszukiwarka FAISS dostarczyła poprawny kontekst (`rag_context_hit` = `true`).
   - Porównaj wyniki similarity score w dwóch podgrupach:
     - Gdy kontekst został trafiony (`rag_context_hit` = `true`).
     - Gdy kontekst NIE został trafiony (`rag_context_hit` = `false`).
     - **Interpretacja**: Jeśli similarity score jest wysoki mimo braku kontekstu, oznacza to, że model pamięta fakty ze swoich wag (zamknięty zbiór wiedzy) LUB silnie halucynuje, dopasowując się stylistycznie do wzorca. Jeśli similarity score drastycznie spada przy braku kontekstu, model jest wysoce zależny od wyszukiwarki.

3. **Analiza zachowania przy braku kontekstu (Refusal test)**:
   - Sprawdź, czy model poprawnie odmawia odpowiedzi (np. wypisuje *"Na podstawie dostarczonego kontekstu nie mogę..."*) w sytuacjach, gdy kontekst jest niepasujący lub pusty.
   - Wychwyć przypadki, gdzie oczekiwana odpowiedź była odmową, a model wygenerował pełną odpowiedź (halucynacja/zmyślanie).

4. **Analiza długości i stylu wygenerowanych odpowiedzi**:
   - Oblicz średnią długość wygenerowanych odpowiedzi w słowach i porównaj ją ze średnią długością odpowiedzi oczekiwanych (`expected_answer` vs `generated_answer`).
   - Wykryj, czy model ma tendencję do przegadania (generuje odpowiedzi 2-3 razy dłuższe niż wzorzec).

5. **Weryfikacja wierności semantycznej i logicznej (Semantic & Logical Equivalence 1:1)**:
   - Zbadaj wygenerowane pary pod kątem stosunku **1:1** do oryginalnych reguł z kryteriów akceptacji. Upewnij się, że:
     - Pytania i odpowiedzi nie wprowadzają żadnych nieautoryzowanych założeń (np. nie wymyślają nazw pól formularza czy dodatkowych kroków procedur, o których kontekst milczy).
     - Model precyzyjnie przenosi role aktorów (np. *przedsiębiorca*, *redaktor*) bez ich synonimizowania na role niezdefiniowane w wymaganiach.
     - Wszystkie limity liczbowe, terminy i wartości liczbowe (np. *30 dni*, *200 dni*, *300 roboczogodzin*) są odwzorowane ze 100% precyzją.

## Narzędzia i komendy do uruchomienia
Uruchom dedykowany analizator wyników testów:
```powershell
python d:\MGR_2026\commands\analyze_project.py --mode testing
```
Ten skrypt sparsuje wszystkie pliki testowe JSON, obliczy statystyki trafień RAG, rozkład ocen podobieństwa oraz porówna poszczególne modele i wersje.

## Oczekiwane wnioski i metryki
Raport końcowy powinien wskazać:
- Średni similarity score dla każdego modelu i domeny (np. EuroLLM: 0.935 vs Bielik: 0.920).
- Skuteczność retrievera FAISS (context hit rate).
- Wskaźnik poprawnych odmów (refusal accuracy).
- Typowe błędy i przykłady halucynacji (np. gdy model zmyśla szczegóły techniczne).
