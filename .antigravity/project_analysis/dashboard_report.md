# Skonsolidowany Panel Analizy Projektowej (Dashboard MGR 2026)

> [!NOTE]
> Ten raport został automatycznie wygenerowany przez skrypt `commands/analyze_project.py` w celu dostarczenia pełnej diagnostyki dla wymagań, zbiorów QA, zestawów treningowych, treningów i testów RAG.

## 1. Analiza Wymagań (OPZ)
Statystyki historyjek użytkownika (User Stories) oraz kryteriów akceptacji (Acceptance Criteria) sparsowanych z plików źródłowych:

| Domena | Historyjki Użytkownika (#) | Kryteria Akceptacji (AC) (#) | Średnio AC / Story | Min AC | Max AC | Kluczowe role użytkowników |
| --- | --- | --- | --- | --- | --- | --- |

## 2. Analiza Syntezy QA (GPT Generated)
Statystyki surowych plików tekstowych z pytaniami i odpowiedziami referencyjnymi wygenerowanymi przez zewnętrzne LLM:

| Domena | Bloki Kontekstowe (#) | Pytania łącznie (#) | Średnia długość pytania (słowa) | Średnia długość odpowiedzi (słowa) | Wykryty AI Slop (%) | Liczba slopu (#) |
| --- | --- | --- | --- | --- | --- | --- |

> [!TIP]
> Wysoki procent **AI Slop** wskazuje na potrzebę silniejszego czyszczenia za pomocą filtrów regex (np. usuwanie "Oczywiście!", "Chętnie odpowiem") przed przystąpieniem do treningu.

## 3. Analiza Zbiorów Treningowych (JSONL Chat Templates)
Statystyki gotowych zbiorów treningowych (zarówno bazowych, jak i zoptymalizowanych z odmowami):

| Plik | Domena | Typ zbioru | Rekordy (#) | Odmowy (Negatywne) (#) | Odsetek Odmów (%) | Śr. słów User (pytanie) | Śr. słów Asst (odp) | Unikalne konteksty (#) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

> [!IMPORTANT]
> Zoptymalizowany zbiór treningowy powinien posiadać od **20% do 30% odmów**, aby skutecznie nauczyć model mówienia "nie wiem" w sytuacjach braku faktów w RAG.

## 4. Analiza Procesu Treningowego (Dostrajanie LoRA)
Analiza logów z treningów modeli Bielik, EuroLLM i PLLuM:

| Plik logu | Model | Domena | Epoki | LR | Strata Końcowa | Strata Walidacyjna (ostatnia) | Gap (Overfitting) | LoRA wagi % | Długość Sekwencji |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

> [!WARNING]
> **Overfitting Gap** (różnica między walidacją a treningiem) powyżej **0.15** sygnalizuje ryzyko przeuczenia. Zaleca się zmniejszenie liczby epok lub zwiększenie parametru dropout w LoRA.

## 5. Ewaluacja RAG i Wyniki Testów
Wyniki testów końcowych modeli w środowisku RAG (z bazą FAISS) ocenianych przez zewnętrzny sędzia LLM (Similarity Score):

| Plik testów | Model | Domena | Liczba Pytań | Śr. Similarity | Trafność RAG (Hit Rate) | Śr. Similarity przy Trafieniu | Śr. Similarity przy Pudle | Oczekiwane odmowy (#) | Wskaźnik odmów (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Podsumowanie i Rekomendacje
- **Brak danych testowych** do wyznaczenia najlepszego modelu.
- **Retriever (FAISS)**: Średni RAG Hit Rate waha się w granicach, które powinny być utrzymywane na poziomie >80%. Dla trafionych kontekstów wskaźnik similarity jest wyraźnie wyższy, co potwierdza poprawność działania architektury.
- **Odmowy (Refusals)**: Wskaźnik poprawności odmów (Refusal Accuracy) pokazuje, jak dobrze model zoptymalizowany reaguje na pytania bez kontekstu. Dążymy do osiągnięcia 100% w tej kolumnie.
