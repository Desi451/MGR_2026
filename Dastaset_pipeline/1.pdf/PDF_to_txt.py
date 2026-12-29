import os
import sys
import fitz
import re
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PDF_CONFIGS = [
    {
        'input': os.path.join(BASE_DIR, 'data', 'opieka_v2.pdf'),
        'output': os.path.join(BASE_DIR, 'output', 'opieka_v2.txt'),
        'start_page': 1,
    },
    {
        'input': os.path.join(BASE_DIR, 'data', 'rynek.pdf'),
        'output': os.path.join(BASE_DIR, 'output', 'rynek.txt'),
        'start_page': 5,
    },
    {
        'input': os.path.join(BASE_DIR, 'data', 'uokik.pdf'),
        'output': os.path.join(BASE_DIR, 'output', 'uokik.txt'),
        'start_page': 3,
    },
]

MIN_CHUNK_LENGTH = 200
CHUNKS_PER_PAGE = 3

def clean_text(raw_text):
    text = raw_text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\s+([,.:;?!])', r'\1', text)
    text = re.sub(r'(?<=[a-ząćęłńóśźż0-9)"”])\.(?=[A-ZĄĆĘŁŃÓŚŹŻ])', '. ', text)
    return text.strip()


def remove_page_number(text):
    text = re.sub(r'^\s*\d{1,3}\s*\n', '', text)
    return text


def split_into_sentence_chunks(full_text, num_chunks):
    if not full_text or len(full_text) < MIN_CHUNK_LENGTH:
        return []

    text_len = len(full_text)

    if num_chunks <= 1 or text_len < MIN_CHUNK_LENGTH * num_chunks:
        return [full_text]

    chunks = []
    current_start = 0

    for i in range(num_chunks - 1):
        target_pos = int(text_len * (i + 1) / num_chunks)

        if target_pos <= current_start:
            target_pos = current_start + MIN_CHUNK_LENGTH

        match = re.search(r'[.!?]\s', full_text[target_pos:])
        if match:
            split_pos = target_pos + match.end()
        else:
            break

        if split_pos >= text_len:
            break

        chunk = full_text[current_start:split_pos].strip()
        if chunk and len(chunk) >= MIN_CHUNK_LENGTH:
            chunks.append(chunk)
            current_start = split_pos

    last_chunk = full_text[current_start:].strip()
    if last_chunk and len(last_chunk) >= MIN_CHUNK_LENGTH:
        chunks.append(last_chunk)

    return chunks


def process_pdf(pdf_path, output_path, start_page=1):
    if not os.path.exists(pdf_path):
        print(f"ERROR: File '{pdf_path}' not found.")
        return False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        doc = fitz.open(pdf_path)
        total_pages = doc.page_count
        pages_to_process = total_pages - (start_page - 1)

        print(f" {total_pages} pages. processing {pages_to_process} (from page {start_page})...")

        all_raw_text = []
        for page_idx in tqdm(range(start_page - 1, total_pages), desc="  extracting text"):
            page = doc[page_idx]
            raw_text = page.get_text()
            if not raw_text.strip():
                continue
            raw_text = remove_page_number(raw_text)
            all_raw_text.append(raw_text)

        doc.close()

        combined_raw = '\n'.join(all_raw_text)
        cleaned_text = clean_text(combined_raw)

        target_chunks = pages_to_process * CHUNKS_PER_PAGE
        chunks = split_into_sentence_chunks(cleaned_text, target_chunks)

        with open(output_path, 'w', encoding='utf-8') as output_file:
            for i, chunk in enumerate(chunks):
                output_file.write(
                    f"=============== PART {i + 1}/{len(chunks)} ===============\n\n"
                )
                output_file.write(chunk)
                output_file.write(
                    f"\n\n=============== END OF PART ===============\n\n"
                )

        print(f" saved {len(chunks)} chunks -> {output_path}")
        return True

    except Exception as e:
        print(f"\n{e}")
        return False

if __name__ == "__main__":
    print("pdf => txt")
    print("=" * 60)

    results = [
        process_pdf(
            pdf_path=config['input'],
            output_path=config['output'],
            start_page=config['start_page'],
        )
        for config in PDF_CONFIGS
    ]

    if not all(results):
        print("ERROR: not all txt files were generated")
        sys.exit(1)

    print("txt generated")
    print("=" * 60)
