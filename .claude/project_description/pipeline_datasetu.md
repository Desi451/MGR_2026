# Pipeline Tworzenia Datasetu Treningowo-Testowego (x_Dastaset_pipeline)

Niniejszy dokument opisuje architekturę oraz poszczególne etapy 5-fazowego, zautomatyzowanego potoku (pipeline) służącego do konwersji surowych dokumentów przetargowych (PDF) w ustrukturyzowany dataset treningowy i testowy (format JSONL). Surowe dokumenty PDF (np. OPZ — Opis Przedmiotu Zamówienia) stanowią jedynie **bazę wejściową (seed)** — pipeline celowo rozbudowuje i augmentuje materiał źródłowy za pomocą generacji LLM, tworząc bogaty zbiór wymagań funkcjonalnych i par QA o jakości znacznie wykraczającej poza oryginalny tekst.

### Modele Docelowe

Dataset służy do fine-tuningu (QLoRA, 4-bit) oraz ewaluacji trzech polskojęzycznych modeli o rozmiarach 8-11B, trenowanych za pomocą orkiestratora (`model_training/orchestrator.py`):

| Model | Baza | Rozmiar | Skrypt treningowy |
|---|---|---|---|
| **EuroLLM-9B-Instruct** | `utter-project/EuroLLM-9B-Instruct` | 9B | `eurollm_new/finetune.py` |
| **Llama-PLLuM-8B-instruct** | PLLuM | 8B | `pllum_new/finetune_uokik.py` |
| **Bielik-11B-v3.0-Instruct** | Bielik | 11B | `bielik_new/finetune.py` |

Kluczowe parametry treningu: LoRA r=16, α=32, dropout=0.1, max_seq_length=1024, batch_size=2, gradient_accumulation=16, learning_rate=2e-4, 3 epoki z early stopping (patience=3).


---

## Schemat Blokowy Pipeline

```mermaid
graph TD
    A[Surowy PDF, np. OPZ] -->|1.pdf / PDF_to_txt.py| B[Czysty Tekst TXT]
    B -->|2.requirements / generate_req.py| C[Ustrukturyzowane Wymagania <br> Historyjka + Kryteria]
    C -->|2.requirements / audit_requirements.py| D[Zaokceptowane Wymagania]
    D -->|3.Qa / gen_qa.py| E[Surowe Pary Pytanie-Odpowiedź]
    E -->|3.Qa / delete_duplitactes.py| F[Unikalne Pary QA]
    F -->|4.dataset / create_dataset.py| G[Dataset JSONL z Kontekstem]
    G -->|5.dataset_check / check_length.py| H[Gotowy Dataset do Treningu]
```

---

## Opis Poszczególnych Etapów

### Etap 1: Ekstrakcja Tekstu z PDF (`1.pdf`)
* **Cel:** Zamiana nieustrukturyzowanych dokumentów binarnych w format czytelny dla algorytmów NLP.
* **Proces:** Skrypt `PDF_to_txt.py` wczytuje pliki PDF z katalogu `data/` (np. Opisy Przedmiotu Zamówienia, specyfikacje techniczne UOKiK) i dokonuje ekstrakcji czystego tekstu bez formatowania, zapisując go w pliku `.txt` w katalogu `output/`.

### Etap 2: Podział i Generowanie Wymagań (`2.requirements`)
* **Cel:** Zamiana surowego tekstu w formalną specyfikację w formacie inżynierii wymagań.
* **Proces:** 
  1. Skrypt `generate_req.py` wczytuje oczyszczony tekst, dzieli go na logiczne segmenty i na ich podstawie generuje formalne **Historyjki Użytkownika** (User Stories: *Jako... Chcę... Aby...*) oraz powiązane z nimi **Kryteria Akceptacji** (Acceptance Criteria) w formacie behawioralnym `Given-When-Then` (*Mając... Gdy... Wtedy...*).
  2. Skrypt `audit_requirements.py` dokonuje automatycznego audytu wygenerowanych wymagań, sprawdzając ich spójność logiczną, poprawność językową oraz eliminując błędy formalne w strukturze kryteriów akceptacji.

### Etap 3: Generowanie Par Pytanie-Odpowiedź (`3.Qa`)
* **Cel:** Przygotowanie bazy pytań testowych i treningowych (gold standard).
* **Proces:**
  1. Skrypt `gen_qa.py` analizuje zaakceptowane historyjki i kryteria, po czym generuje logicznie powiązane pytania (które użytkownik systemu mógłby zadać) oraz idealne, merytoryczne odpowiedzi oparte wyłącznie na kryteriach akceptacji.
  2. Skrypt `delete_duplitactes.py` (filtrowanie) analizuje wygenerowaną bazę pytań i usuwa duplikaty oraz pary zbyt bliskie semantycznie, co zapobiega wyciekowi danych (data leakage) oraz zapewnia wysoką różnorodność i jakość pytań.

### Etap 4: Kompilacja Datasetu (`4.dataset`)
* **Cel:** Połączenie pytań, odpowiedzi i kontekstów źródłowych w ostateczny format instrukcyjny.
* **Proces:** Skrypt `create_dataset.py` konsoliduje dane w ustrukturyzowany plik JSONL (zgodny z formatem konwersacyjnym OpenAI / HuggingFace ShareGPT). Każdy rekord zawiera trzy role:
  * `system`: System prompt definiujący rolę eksperta.
  * `user`: Pytanie połączone z twardym kontekstem pobranym z etapu 2.
  * `assistant`: Oczekiwana odpowiedź merytoryczna (lub odpowiednia formuła odmowy w przypadku pytań syntetycznie zaburzonych).

### Etap 5: Walidacja i Weryfikacja Techniczna (`5.dataset_check`)
* **Cel:** Kontrola parametrów fizycznych datasetu przed procesem fine-tuningu.
* **Proces:**
  1. Skrypt `check_length.py` tokenizuje dataset i weryfikuje długość sekwencji (token length), dbając o to, by żadna próbka nie przekroczyła okna kontekstowego modelu (context window limits).
  2. Skrypt `update_system_prompt.py` umożliwia globalne, zautomatyzowane modyfikowanie i standaryzację systemowego promptu we wszystkich próbkach przed rozpoczęciem treningu.
