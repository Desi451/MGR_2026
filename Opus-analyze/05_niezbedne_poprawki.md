# 05 — Niezbędne poprawki (aby nie było błędów)

> **Wyłącznie dokumentacja.** Ten raport NIE modyfikuje kodu — opisuje usterki, lokalizację
> (`plik:linia`), objaw i proponowaną poprawkę. Skrypty czysto testowe pominięto, z wyjątkiem
> krytycznego zgłoszenia bezpieczeństwa (pkt 5).
> Priorytety: 🔴 blokujące uruchomienie · 🟠 ryzyko cichego błędu · 🟡 higiena/jakość.

---

## 🔴 1. Martwe, hardkodowane ścieżki w `1.pdf/PDF_to_txt.py`

**Lokalizacja:** `x_Dastaset_pipeline/1.pdf/PDF_to_txt.py:9-22` (`PDF_CONFIGS`).

**Objaw:** ścieżki wskazują nieistniejące katalogi:
```
input : D:/MGR_2026/pdf_pipeline/data/rynek.pdf
output: D:/MGR_2026/xxx_Dataset_analysis/pdf/output/rynek.txt
```
Faktyczne dane są w `x_Dastaset_pipeline/1.pdf/data/{uokik,opieka,rynek}.pdf`, a wyjście
powinno trafiać do `x_Dastaset_pipeline/1.pdf/output/`. Skrypt **nie uruchomi się** — `process_pdf()`
zwróci "Plik nie został znaleziony" dla każdego PDF (folder został przemianowany na `x_Dastaset_pipeline`).

**Proponowana poprawka:** wyznaczyć ścieżki względnie od pliku, np.
`KATALOG = os.path.dirname(__file__)`, `input = os.path.join(KATALOG, 'data', 'rynek.pdf')`,
`output = os.path.join(KATALOG, 'output', 'rynek.txt')`.

---

## 🔴 2. Zakomentowane domeny w `4.dataset/create_dataset.py`

**Lokalizacja:** `x_Dastaset_pipeline/4.dataset/create_dataset.py:16-20` (`DOMENY`).

**Objaw:** aktywna jest tylko domena `opieka`; `rynek` i `uokik` są **zakomentowane**:
```python
DOMENY = {
    "opieka": {...},
    #"rynek":  {...},
    #"uokik":  {...},
}
```
Wywołanie `python create_dataset.py uokik` zostanie odrzucone przez `argparse`
(`choices=DOMENY.keys()`), bo `uokik` nie jest dostępne. Regeneracja datasetów uokik/rynek
jest niemożliwa bez ręcznej zmiany.

**Proponowana poprawka:** odkomentować wpisy `rynek` i `uokik` przed regeneracją tych domen.

---

## 🟠 3. Błąd trybu zapisu w `3.Qa/gen_qa.py`

**Lokalizacja:** `x_Dastaset_pipeline/3.Qa/gen_qa.py:478`.

**Objaw:**
```python
tryb = 'w' if i == 0 and stat_fragmentow == 0 else 'a'
```
Tryb `'w'` (nadpisanie pliku) zachodzi tylko, gdy `i == 0`. Jeśli **pierwszy fragment (i=0)
nie wygeneruje żadnej pary** (filtr/błąd API), warunek nigdy więcej nie da `'w'`, a kolejne
zapisy użyją `'a'` (dopisanie) — nowe dane **doklejają się do starej zawartości** pliku
z poprzedniego uruchomienia. Skutek: zanieczyszczony, zduplikowany dataset.

**Proponowana poprawka:** użyć jawnej flagi pierwszego zapisu, np.
`pierwszy_zapis = True` ustawianej na `False` po pierwszym faktycznym zapisie, i wybierać tryb
na jej podstawie (lub nadpisać/utworzyć pusty plik raz, przed pętlą).

---

## 🟠 4. Brak walidacji istnienia indeksu/chunków FAISS w ścieżce RAG

**Lokalizacja:** rdzeń `model_training/rag_common.py` (ładowanie `RAG_NEW/{domena}/preprocessing_faiss_index.bin`
i `preprocessing_doc_chunks.json`).

**Objaw:** brak pliku indeksu/chunków → twardy wyjątek `faiss.read_index(...)` / `open(...)`
bez czytelnego komunikatu i bez wskazania, której domeny dotyczy. Łatwo o to przy niezbudowanym
indeksie dla danej domeny.

**Proponowana poprawka:** przed odczytem sprawdzić `os.path.exists(...)` i zwrócić jednoznaczny
komunikat ("Brak indeksu FAISS dla domeny X — uruchom RAG_NEW/build_index.py") zamiast surowego stack trace.

---

## 🔴 5. Eksponowany klucz API (bezpieczeństwo) — do weryfikacji i rotacji

**Lokalizacja:** skrypt pomocniczy `analytics/.../test_datasets_curl.py` (zgłoszone w analizie;
**do potwierdzenia** — pliku nie otwierano w tym raporcie ze względu na zasadę nie-czytania sekretów).

**Objaw:** zgłoszono zaszyty na stałe klucz (Cerebras, `csk-...`) jako `DEFAULT_API_KEY`.
Mimo że to skrypt testowy, **klucz w repozytorium = wyciek poświadczeń**.

**Proponowana poprawka:** (1) **zrotować/unieważnić** klucz po stronie dostawcy; (2) pobierać
klucz wyłącznie z `os.getenv(...)` / `.env`; (3) upewnić się, że plik nie jest w historii gita
lub wyczyścić historię; (4) dodać wzorzec do `.gitignore`.

---

## 🟡 6. Możliwy rozjazd separatorów przy deduplikacji

**Lokalizacja:** `3.Qa/delete_duplitactes.py` (łączenie `"\n\n---\n".join(...)`) vs
`4.dataset/create_dataset.py` (podział `re.split(r'\n---\n', content)`).

**Objaw:** deduplikacja zapisuje bloki rozdzielone `\n\n---\n`, a tworzenie datasetu dzieli na
`\n---\n`. Podział zadziała (wzorzec jest podciągiem), ale warto potwierdzić, że po deduplikacji
żadna para nie zostaje sklejona/rozcięta nieprawidłowo — różnica w liczbie pustych linii bywa
źródłem subtelnych błędów ekstrakcji.

**Proponowana poprawka:** ujednolicić separator między oboma skryptami (jeden, wspólny string)
i dodać kontrolny log liczby bloków przed/po.

---

## 🟡 7. Niekompletny `requirements.txt` (root)

**Lokalizacja:** `requirements.txt` (katalog główny) — tylko `openai`, `python-dotenv`, `tqdm`.

**Objaw:** brak zależności ML (torch, transformers, peft, bitsandbytes, sentence-transformers,
faiss) — środowiska nie da się odtworzyć z głównego manifestu; faktyczne zależności są w
`model_training/requirements-training.txt`.

**Proponowana poprawka:** scalić w jeden kompletny manifest z przypiętymi wersjami lub jawnie
odesłać w README do `requirements-training.txt`.

---

## 🟡 8. Cicha detekcja domeny z fallbackiem do `uokik`

**Lokalizacja:** logika `re.search(r'model_(uokik|rynek|opieka)', MODEL_PATH)` z domyślnym
`"uokik"` (ścieżki adapterów, rdzeń RAG/testów).

**Objaw:** niepasująca nazwa ścieżki → po cichu wybrana domena `uokik` (zły indeks RAG i zły
system prompt) bez ostrzeżenia.

**Proponowana poprawka:** przy braku dopasowania przerwać z błędem albo wymusić jawny argument
`--domain` zamiast cichego fallbacku.

---

## Checklista przed uruchomieniem pełnego pipeline

- [ ] Naprawione ścieżki w `PDF_to_txt.py` (pkt 1).
- [ ] Odkomentowane domeny `rynek`/`uokik` w `create_dataset.py` (pkt 2).
- [ ] Poprawiony tryb zapisu w `gen_qa.py` (pkt 3) i wyczyszczone stare `dataset_*.txt`.
- [ ] Zbudowane indeksy FAISS dla wszystkich potrzebnych domen (`RAG_NEW/build_index.py`).
- [ ] Klucz API zrotowany i usunięty z kodu (pkt 5).
- [ ] Kompletne zależności w jednym środowisku (pkt 7).

> Uwaga: powyższe to **dokumentacja** — żaden plik projektu nie został zmieniony.
