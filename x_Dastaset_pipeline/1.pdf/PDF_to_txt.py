import os
import fitz  # Biblioteka PyMuPDF
import re
from tqdm import tqdm

# --- KONFIGURACJA PER-PDF ---
PDF_CONFIGS = [
    # {
    #     'input': 'D:/MGR_2026/pdf_pipeline/data/rynek.pdf',
    #     'output': 'D:/MGR_2026/xxx_Dataset_analysis/pdf/output/rynek.txt',
    #     'start_page': 5,  # Spis treści na stronach 2-4
    # },
    {
        'input': 'D:/MGR_2026/pdf_pipeline/data/opieka_v2.pdf',
        'output': 'D:/MGR_2026/xxx_Dataset_analysis/pdf/output/opieka_v2.txt',
        'start_page': 1,  # Brak dedykowanego spisu treści
    },
    # {
    #     'input': 'D:/MGR_2026/pdf_pipeline/data/uokik.pdf',
    #     'output': 'D:/MGR_2026/xxx_Dataset_analysis/pdf/output/uokik.txt',
    #     'start_page': 3,  # Spis treści na stronach 1-2
    # },
]

# Minimalna długość chunka (w znakach) - krótsze chunki są pomijane
MIN_CHUNK_LENGTH = 200

# Ile chunków na stronę (orientacyjnie) — docelowo ~3 chunki na stronę
CHUNKS_PER_PAGE = 3


# --- FUNKCJE POMOCNICZE ---
def clean_text(raw_text):
    """
    Czyści tekst: usuwa nadmiarowe spacje, łączy połamane linie,
    naprawia formatowanie wokół interpunkcji.
    """
    # Zamień znaki nowej linii na spacje
    text = raw_text.replace('\n', ' ')
    # Usuń wielokrotne spacje
    text = re.sub(r'\s+', ' ', text)
    # Usuń spacje przed znakami interpunkcyjnymi
    text = re.sub(r'\s+([,.:;?!])', r'\1', text)
    # Po kropce kończącej zdanie dodaj spację jeśli brak
    text = re.sub(r'\.(?=[a-zA-ZĄąĆćĘęŁłŃńÓóŚśŹźŻż])', '. ', text)
    return text.strip()


def remove_page_number(text):
    """
    Usuwa samotny numer strony z początku tekstu strony PDF.
    """
    text = re.sub(r'^\s*\d{1,3}\s*\n', '', text)
    return text


def split_into_sentence_chunks(full_text, num_chunks):
    """
    Dzieli cały tekst na num_chunks częśći.
    Każdy chunk kończy się na granicy zdania (kropka/wykrzyknik/pytajnik + spacja).
    Algorytm: oblicz przybliżona pozycję, następnie szukaj DO PRZODU
    pierwszej kropki (+ spacja) i tam zamknij chunk.
    """
    if not full_text or len(full_text) < MIN_CHUNK_LENGTH:
        return []

    text_len = len(full_text)

    if num_chunks <= 1 or text_len < MIN_CHUNK_LENGTH * num_chunks:
        return [full_text]

    chunks = []
    current_start = 0

    for i in range(num_chunks - 1):
        # Oblicz przybliżoną pozycję podziału
        target_pos = int(text_len * (i + 1) / num_chunks)

        # Nie cofaj się za current_start
        if target_pos <= current_start:
            target_pos = current_start + MIN_CHUNK_LENGTH

        # Szukaj DO PRZODU najbliższego końca zdania (. ! ? po którym jest spacja)
        match = re.search(r'[.!?]\s', full_text[target_pos:])
        if match:
            split_pos = target_pos + match.end()
        else:
            # Brak kolejnego zdania — reszta to jeden chunk
            break

        if split_pos >= text_len:
            break

        chunk = full_text[current_start:split_pos].strip()
        if chunk and len(chunk) >= MIN_CHUNK_LENGTH:
            chunks.append(chunk)
            current_start = split_pos

    # Ostatni chunk — reszta tekstu
    last_chunk = full_text[current_start:].strip()
    if last_chunk and len(last_chunk) >= MIN_CHUNK_LENGTH:
        chunks.append(last_chunk)

    return chunks


# --- GŁÓWNA FUNKCJA ---
def process_pdf(pdf_path, output_path, start_page=1):
    """
    1. Wyciąga tekst ze WSZYSTKICH stron (od start_page)
    2. Łączy w jeden ciągły tekst
    3. Czyści
    4. Dzieli na chunki zakończone pełnymi zdaniami
    5. Zapisuje do pliku
    """
    if not os.path.exists(pdf_path):
        print(f"BŁĄD: Plik '{pdf_path}' nie został znaleziony.")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"\nRozpoczynam przetwarzanie: {os.path.basename(pdf_path)}")
    print(f"  Start od strony: {start_page}")

    try:
        doc = fitz.open(pdf_path)
        total_pages = doc.page_count
        pages_to_process = total_pages - (start_page - 1)

        print(f"  Znaleziono {total_pages} stron. Przetwarzam {pages_to_process} (od strony {start_page})...")

        # KROK 1: Wyciągnij i połącz tekst ze wszystkich stron
        all_raw_text = []
        for page_idx in tqdm(range(start_page - 1, total_pages), desc="  Ekstrakcja tekstu"):
            page = doc[page_idx]
            raw_text = page.get_text()
            if not raw_text.strip():
                continue
            # Usuń numer strony z początku
            raw_text = remove_page_number(raw_text)
            all_raw_text.append(raw_text)

        doc.close()

        # KROK 2: Połącz cały tekst i wyczyść
        combined_raw = '\n'.join(all_raw_text)
        cleaned_text = clean_text(combined_raw)

        if not cleaned_text:
            print(f"  UWAGA: Brak tekstu do przetworzenia!")
            return

        # KROK 3: Oblicz docelową liczbę chunków (~3 na stronę)
        target_chunks = pages_to_process * CHUNKS_PER_PAGE
        print(f"  Długość tekstu: {len(cleaned_text)} znaków")
        print(f"  Docelowa liczba chunków: ~{target_chunks}")

        # KROK 4: Podziel na chunki na granicach zdań
        chunks = split_into_sentence_chunks(cleaned_text, target_chunks)

        # KROK 5: Zapisz do pliku
        with open(output_path, 'w', encoding='utf-8') as output_file:
            for i, chunk in enumerate(chunks):
                output_file.write(
                    f"=============== CZĘŚĆ {i + 1}/{len(chunks)} ===============\n\n"
                )
                output_file.write(chunk)
                output_file.write(
                    f"\n\n=============== KONIEC CZĘŚCI ===============\n\n"
                )

        print(f"  Gotowe! Zapisano {len(chunks)} chunków -> {output_path}")

    except Exception as e:
        print(f"\n  Wystąpił nieoczekiwany błąd: {e}")
        import traceback
        traceback.print_exc()


# --- URUCHOMIENIE ---
if __name__ == "__main__":
    print("=" * 60)
    print("PDF -> TXT Pipeline")
    print("=" * 60)

    for config in PDF_CONFIGS:
        process_pdf(
            pdf_path=config['input'],
            output_path=config['output'],
            start_page=config['start_page'],
        )

    print("\n" + "=" * 60)
    print("Wszystkie pliki przetworzone!")
    print("=" * 60)
