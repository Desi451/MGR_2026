import os
import re
import sys
import logging
import argparse
from tqdm import tqdm

BASE_DIR = os.path.dirname(__file__)
QA_DIR = os.path.join(BASE_DIR, 'output')

DOMAINS = {
    "opieka_v2": "dataset_opieka_v2.txt",
    "rynek":  "dataset_rynek.txt",
    "uokik": "dataset_uokik.txt",
}

JACCARD_THRESHOLD = 0.75

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(BASE_DIR, "delete_duplicates.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Removes duplicate QA pairs from a dataset"
    )
    parser.add_argument(
        "domain",
        choices=DOMAINS.keys(),
        help="Domain to process (opieka_v2 / rynek / uokik)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=JACCARD_THRESHOLD,
        help=f"Jaccard threshold for treating a pair as a duplicate (default: {JACCARD_THRESHOLD})"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report duplicates, do not overwrite the file"
    )
    return parser.parse_args()


def extract_question(block):
    match = re.search(r'Pytanie:\s*(.*?)(?:\n\n|\nOdpowied)', block, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def normalize(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return set(text.split())


def jaccard(set_a, set_b):
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def extract_context(block):
    return block.split('\nPytanie:')[0] if '\nPytanie:' in block else ""


def differ_by_negation(set_a, set_b):
    difference = set_a ^ set_b
    return "nie" in difference or "bez" in difference or any("nie" + word in difference for word in difference)


def deduplicate_blocks(blocks, threshold):
    unique_blocks = []
    sets_by_context = {}
    duplicates = []

    for block in tqdm(blocks, desc="Deduplication"):
        question = extract_question(block)
        if not question:
            unique_blocks.append(block)
            continue

        word_set = normalize(question)

        unique_sets = sets_by_context.setdefault(extract_context(block), [])

        is_duplicate = False
        for seen_set in unique_sets:
            if jaccard(word_set, seen_set) >= threshold and not differ_by_negation(word_set, seen_set):
                is_duplicate = True
                duplicates.append(question)
                break

        if not is_duplicate:
            unique_blocks.append(block)
            unique_sets.append(word_set)

    return unique_blocks, duplicates


def main():
    args = parse_arguments()

    file_name = DOMAINS[args.domain]
    path = os.path.join(QA_DIR, file_name)

    if not os.path.exists(path):
        logger.error(f"File does not exist: {path}")
        sys.exit(1)

    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()

    logger.info(f"=== Deduplication: {file_name} ===")
    logger.info(f"Jaccard threshold: {args.threshold}")

    blocks = [b.strip() for b in re.split(r'\n---\n', content) if b.strip()]
    logger.info(f"Blocks before deduplication: {len(blocks)}")

    unique, duplicates = deduplicate_blocks(blocks, args.threshold)

    logger.info("")
    logger.info("=" * 50)
    logger.info(f"  Before:  {len(blocks)} QA pairs")
    logger.info(f"  After:   {len(unique)} QA pairs")
    logger.info(f"  Removed: {len(duplicates)} duplicates ({len(duplicates)/len(blocks)*100:.1f}%)")
    logger.info("=" * 50)

    if duplicates:
        logger.info("\nExamples of removed duplicates (max 10):")
        for i, dup in enumerate(duplicates[:10]):
            logger.info(f"  {i+1}. {dup[:120]}...")

    if args.dry_run:
        logger.info("\n[DRY RUN] The file was not modified.")
    else:
        output = "".join(f"{block}\n\n---\n" for block in unique)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(output)
        logger.info(f"\nOverwrote file: {path}")


if __name__ == "__main__":
    main()
