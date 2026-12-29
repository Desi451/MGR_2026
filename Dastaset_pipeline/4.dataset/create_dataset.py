import json
import re
import os
import sys
import logging
import argparse
from tqdm import tqdm

from split_dataset import SPLITS_DIR, build_splits

BASE_DIR = os.path.dirname(__file__)
INPUT_DIR = os.path.join(BASE_DIR, '..', '3.Qa', 'output')
REQUIREMENTS_DIR = os.path.join(BASE_DIR, '..', '2.requirements', 'output')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

DOMAINS = {
    "opieka_v2": {"input": "dataset_opieka_v2.txt", "output_prefix": "dataset_opieka_v2"},
    "rynek": {"input": "dataset_rynek.txt", "output_prefix": "dataset_rynek"},
    "uokik": {"input": "dataset_uokik.txt", "output_prefix": "dataset_uokik"},
}

SYSTEM_PROMPTS = {
    "uokik": "Jesteś asystentem specjalizującym się w obsłudze platformy informacyjnej Urzędu Ochrony Konkurencji i Konsumentów (UOKiK). "
             "Twoim zadaniem jest udzielanie precyzyjnych, rzeczowych odpowiedzi na pytania dotyczące wymagań funkcjonalnych systemu, "
             "treści serwisu oraz informacji z zakresu ochrony konsumentów i konkurencji.",

    "rynek": "Jesteś ekspertem inżynierii wymagań i analizy systemowej. Odpowiadaj na pytania ściśle na podstawie kontekstu. Bezwzględnie przestrzegaj zasad:\n"
             "1. **Faktyczność**: Nie dodawaj interpretacji ani informacji spoza tekstu.\n"
             "2. **Bezpośredniość**: Odpowiedz krótko i wprost, bez zwrotów wprowadzających (np. \"Na podstawie tekstu...\", \"Zgodnie z...\").\n"
             "3. **Obsługa braku danych**: Jeśli w kontekście nie ma odpowiedzi, napisz wyłącznie: 'Dostarczone wymagania funkcjonalne nie precyzują tych informacji.'",

    "opieka_v2": "Jesteś asystentem administracyjnym specjalizującym się w obsłudze Zintegrowanego Systemu Informatycznego (HIS i ERP) Samodzielnego Publicznego Zakładu Opieki Zdrowotnej w Dąbrowie Białostockiej. Odpowiadaj na pytania ściśle na podstawie kontekstu. Bezwzględnie przestrzegaj zasad:\n"
                 "1. **Faktyczność**: Nie dodawaj interpretacji ani informacji spoza tekstu.\n"
                 "2. **Bezpośredniość**: Odpowiedz krótko i wprost, bez zwrotów wprowadzających (np. \"Na podstawie tekstu...\", \"Zgodnie z...\").\n"
                 "3. **Obsługa braku danych**: Jeśli w kontekście nie ma odpowiedzi, napisz wyłącznie: 'Dostarczone wymagania funkcjonalne nie precyzują tych informacji.'",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(BASE_DIR, "create_dataset.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Converts QA pairs to training formats (JSONL ChatML, TXT)"
    )
    parser.add_argument(
        "domain",
        choices=DOMAINS.keys(),
        help="Domain to process (opieka_v2 / rynek / uokik)"
    )
    return parser.parse_args()


def extract_qa_pairs(file_path):
    if not os.path.exists(file_path):
        logger.error(f"Input file '{file_path}' not found.")
        return []

    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    logger.info(f"Loaded file: {file_path} ({len(content)} characters)")

    blocks = re.split(r'\n---\n', content)

    pairs = []

    for block in tqdm(blocks, desc="Extracting blocks"):
        block = block.strip()
        if not block:
            continue

        context_match = re.search(r'Kontekst:\s*(.*?)(?=Pytanie:|$)', block, re.DOTALL)
        block_context = context_match.group(1).strip() if context_match else ""

        qa_pairs = re.findall(
            r'Pytanie:\s*(.*?)\s*Odpowiedź:\s*(.*?)(?=\s*Pytanie:|$)',
            block, re.DOTALL
        )

        if not qa_pairs:
            continue

        for question, answer in qa_pairs:
            clean_q = question.strip()
            clean_a = re.sub(
                r'^\s*\*\*Pytanie\s*\d+:\*\*\s*', '',
                answer.strip(), flags=re.IGNORECASE
            ).strip()

            if clean_q and clean_a:
                pairs.append({
                    "context": block_context,
                    "question": clean_q,
                    "answer": clean_a
                })

    return pairs


def save_jsonl_chatml(pairs, path, system_prompt, with_context=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        for pair in pairs:
            if with_context and pair["context"]:
                user_content = (
                    f"Na podstawie poniższego kontekstu, odpowiedz na pytanie.\n\n"
                    f"Kontekst:\n{pair['context']}\n\n"
                    f"Pytanie: {pair['question']}"
                )
            else:
                user_content = pair["question"]

            json_obj = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": pair["answer"]}
                ]
            }
            if "rodzaj" in pair:
                json_obj["rodzaj"] = pair["rodzaj"]
            f.write(json.dumps(json_obj, ensure_ascii=False) + '\n')

    logger.info(f"  JSONL {'(with context)' if with_context else '(without context)'}: "
                f"{len(pairs)} pairs -> {path}")


def save_txt(pairs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        for i, pair in enumerate(pairs):
            f.write(f"Pytanie: {pair['question']}\n")
            f.write(f"Odpowiedź: {pair['answer']}\n")
            if i < len(pairs) - 1:
                f.write("---\n")

    logger.info(f"  TXT: {len(pairs)} pairs -> {path}")

def report_statistics(pairs):
    if not pairs:
        logger.warning("No pairs for statistical analysis.")
        return

    question_lengths = [len(p["question"].split()) for p in pairs]
    answer_lengths = [len(p["answer"].split()) for p in pairs]
    pairs_with_context = sum(1 for p in pairs if p["context"])

    logger.info("")
    logger.info("=" * 60)
    logger.info("DATASET QUALITY REPORT")
    logger.info("=" * 60)
    logger.info(f"  Total QA pairs:                    {len(pairs)}")
    logger.info(f"  Pairs with context:                {pairs_with_context}")
    logger.info(f"  Pairs without context:             {len(pairs) - pairs_with_context}")
    logger.info(f"  Avg. question length:              {sum(question_lengths)/len(question_lengths):.1f} words")
    logger.info(f"  Avg. answer length:                {sum(answer_lengths)/len(answer_lengths):.1f} words")
    logger.info(f"  Min/Max answer:                    {min(answer_lengths)}/{max(answer_lengths)} words")
    logger.info("=" * 60)

def main():
    args = parse_arguments()

    config = DOMAINS[args.domain]
    system_prompt = SYSTEM_PROMPTS[args.domain]
    input_file = os.path.join(INPUT_DIR, config["input"])
    prefix = config["output_prefix"]

    jsonl_path = os.path.join(OUTPUT_DIR, 'jsonl', f'{prefix}.jsonl')
    jsonl_ctx_path = os.path.join(OUTPUT_DIR, 'jsonl_with_context', f'{prefix}_with_ctx.jsonl')
    txt_path = os.path.join(OUTPUT_DIR, 'txt', f'{prefix}_cleaned.txt')

    logger.info(f"=== Create Dataset: domain '{args.domain}' ===")
    logger.info(f"Input:   {input_file}")
    logger.info(f"Output:  {OUTPUT_DIR}/")

    pairs = extract_qa_pairs(input_file)
    if not pairs:
        logger.error("No QA pairs found. Aborting.")
        sys.exit(1)

    logger.info(f"Extracted {len(pairs)} QA pairs")

    save_jsonl_chatml(pairs, jsonl_path, system_prompt, with_context=False)
    save_jsonl_chatml(pairs, jsonl_ctx_path, system_prompt, with_context=True)
    save_txt(pairs, txt_path)

    report_statistics(pairs)

    logger.info("Train/val/test split by PDF fragments:")
    splits = build_splits(pairs, os.path.join(REQUIREMENTS_DIR, f"req_{args.domain}.json"))
    for name, records in splits.items():
        save_jsonl_chatml(records, os.path.join(SPLITS_DIR, name, f'{prefix}_with_ctx.jsonl'),
                            system_prompt, with_context=True)

    logger.info("\nDone!")


if __name__ == "__main__":
    main()
