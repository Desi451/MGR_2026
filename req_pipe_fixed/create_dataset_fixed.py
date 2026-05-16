import json
import re
import os
from tqdm import tqdm

# --- WYBIERZ DOMENĘ (odkomentuj jedną) ---
DOMENA = "uokik"
# DOMENA = "opieka"
# DOMENA = "rynek"

# --- Ścieżki wejściowe / wyjściowe (wszystko w req_pipe_fixed/) ---
INPUT_FILE  = os.path.join(os.path.dirname(__file__), 'qa_data', f'dataset_{DOMENA}.txt')
OUTPUT_JSONL_RAG  = os.path.join(os.path.dirname(__file__), 'jsonl', f'dataset_{DOMENA}_rag.jsonl')
OUTPUT_JSONL_PLAIN = os.path.join(os.path.dirname(__file__), 'jsonl', f'dataset_{DOMENA}_plain.jsonl')
OUTPUT_TXT  = os.path.join(os.path.dirname(__file__), 'txt', f'dataset_{DOMENA}_cleaned.txt')


def process_qa_file(input_path, output_rag_path, output_plain_path, output_txt_path):
    """
    Parsuje qa_data/dataset_*.txt (format: Kontekst / Pytanie / Odpowiedź / ---)
    i zapisuje do trzech formatów:
      - JSONL RAG:   messages z kontekstem w prompcie użytkownika (do rag_merge)
      - JSONL plain: messages bez kontekstu (samo pytanie + odpowiedź)
      - TXT:         czytelny format tekstowy
    """
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
        print(f"Wczytano: {input_path}")
    except FileNotFoundError:
        print(f"BŁĄD: Plik '{input_path}' nie istnieje.")
        return

    os.makedirs(os.path.dirname(output_rag_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_plain_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)

    # Podział na bloki po separatorze ---
    blocks = re.split(r'\n---\n', content)

    processed = []
    skipped = 0

    for block in tqdm(blocks, desc=f"Parsowanie [{DOMENA}]"):
        block = block.strip()
        if not block:
            continue

        # Wyciągnij kontekst
        context_match = re.search(r'Kontekst:\s*(.*?)(?=Pytanie:|$)', block, re.DOTALL)
        block_context = context_match.group(1).strip() if context_match else ""

        # Wyciągnij pytanie i odpowiedź
        qa_match = re.search(r'Pytanie:\s*(.*?)\s*Odpowiedź:\s*(.*)', block, re.DOTALL)
        if not qa_match:
            skipped += 1
            continue

        pytanie  = qa_match.group(1).strip()
        odpowiedz = qa_match.group(2).strip()

        # Usuń ewentualne artefakty numeracji
        odpowiedz = re.sub(r'^\s*\*\*Pytanie\s*\d+:\*\*\s*', '', odpowiedz, flags=re.IGNORECASE).strip()

        if pytanie and odpowiedz:
            processed.append({
                "context":  block_context,
                "question": pytanie,
                "answer":   odpowiedz
            })

    print(f"Sparsowano: {len(processed)} par, pominięto: {skipped} bloków")

    # --- Zapis JSONL RAG (kontekst wbudowany w prompt użytkownika) ---
    with open(output_rag_path, 'w', encoding='utf-8') as f:
        for pair in processed:
            if pair["context"]:
                user_content = (
                    f"Kontekst:\n{pair['context']}\n\n"
                    f"Pytanie: {pair['question']}"
                )
            else:
                user_content = pair["question"]

            obj = {
                "messages": [
                    {"role": "user",      "content": user_content},
                    {"role": "assistant", "content": pair["answer"]}
                ]
            }
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    print(f"JSONL RAG zapisany: {output_rag_path}")

    # --- Zapis JSONL plain (samo pytanie bez kontekstu) ---
    with open(output_plain_path, 'w', encoding='utf-8') as f:
        for pair in processed:
            obj = {
                "messages": [
                    {"role": "user",      "content": pair["question"]},
                    {"role": "assistant", "content": pair["answer"]}
                ]
            }
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    print(f"JSONL plain zapisany: {output_plain_path}")

    # --- Zapis TXT ---
    with open(output_txt_path, 'w', encoding='utf-8') as f:
        for i, pair in enumerate(processed):
            f.write(f"Pytanie: {pair['question']}\n")
            f.write(f"Odpowiedź: {pair['answer']}\n")
            if i < len(processed) - 1:
                f.write("---\n")
    print(f"TXT zapisany: {output_txt_path}")

    print(f"\n{'='*50}")
    print(f"  Domena: {DOMENA.upper()}")
    print(f"  Rekordów: {len(processed)}")
    print(f"{'='*50}")


if __name__ == "__main__":
    process_qa_file(INPUT_FILE, OUTPUT_JSONL_RAG, OUTPUT_JSONL_PLAIN, OUTPUT_TXT)
