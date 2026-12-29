import os
import re
import sys
import logging
import argparse
from tqdm import tqdm

KATALOG_BAZOWY = os.path.dirname(__file__)
KATALOG_QA = os.path.join(KATALOG_BAZOWY, 'output')

DOMENY = {
    "opieka": "dataset_opieka.txt",
    "opieka_v2": "dataset_opieka_v2.txt",
    "rynek":  "dataset_rynek.txt",
    "uokik": "dataset_uokik.txt",
}

PROG_JACCARD = 0.75

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(KATALOG_BAZOWY, "delete_duplicates.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parsuj_argumenty():
    parser = argparse.ArgumentParser(
        description="Usuwanie zduplikowanych par QA z datasetu"
    )
    parser.add_argument(
        "domena",
        choices=DOMENY.keys(),
        help="Domena do przetworzenia (opieka / rynek / uokik)"
    )
    parser.add_argument(
        "--prog",
        type=float,
        default=PROG_JACCARD,
        help=f"Próg Jaccard do uznania za duplikat (domyślnie: {PROG_JACCARD})"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Tylko raportuj duplikaty, nie nadpisuj pliku"
    )
    return parser.parse_args()


def wyodrebnij_pytanie(blok):
    match = re.search(r'Pytanie:\s*(.*?)(?:\n\n|\nOdpowied)', blok, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def normalizuj(tekst):
    tekst = tekst.lower()
    tekst = re.sub(r'[^\w\s]', '', tekst)
    return set(tekst.split())


def jaccard(set_a, set_b):
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def wyodrebnij_kontekst(blok):
    return blok.split('\nPytanie:')[0] if '\nPytanie:' in blok else ""


def rozni_sie_negacja(set_a, set_b):
    roznica = set_a ^ set_b
    return "nie" in roznica or "bez" in roznica or any("nie" + slowo in roznica for slowo in roznica)


def deduplikuj_bloki(bloki, prog):
    unikalne_bloki = []
    sety_wg_kontekstu = {}
    duplikaty = []

    for blok in tqdm(bloki, desc="Deduplikacja"):
        pytanie = wyodrebnij_pytanie(blok)
        if not pytanie:
            unikalne_bloki.append(blok)
            continue

        zbior_slow = normalizuj(pytanie)

        unikalne_sety = sety_wg_kontekstu.setdefault(wyodrebnij_kontekst(blok), [])

        jest_dup = False
        for widziany_set in unikalne_sety:
            if jaccard(zbior_slow, widziany_set) >= prog and not rozni_sie_negacja(zbior_slow, widziany_set):
                jest_dup = True
                duplikaty.append(pytanie)
                break

        if not jest_dup:
            unikalne_bloki.append(blok)
            unikalne_sety.append(zbior_slow)

    return unikalne_bloki, duplikaty


def main():
    args = parsuj_argumenty()

    nazwa_pliku = DOMENY[args.domena]
    sciezka = os.path.join(KATALOG_QA, nazwa_pliku)

    if not os.path.exists(sciezka):
        logger.error(f"Plik nie istnieje: {sciezka}")
        sys.exit(1)

    with open(sciezka, 'r', encoding='utf-8') as f:
        content = f.read()

    logger.info(f"=== Deduplikacja: {nazwa_pliku} ===")
    logger.info(f"Próg Jaccard: {args.prog}")

    bloki = [b.strip() for b in re.split(r'\n---\n', content) if b.strip()]
    logger.info(f"Bloków przed deduplikacją: {len(bloki)}")

    unikalne, duplikaty = deduplikuj_bloki(bloki, args.prog)

    logger.info("")
    logger.info("=" * 50)
    logger.info(f"  Przed:    {len(bloki)} par QA")
    logger.info(f"  Po:       {len(unikalne)} par QA")
    logger.info(f"  Usunięto: {len(duplikaty)} duplikatów ({len(duplikaty)/len(bloki)*100:.1f}%)")
    logger.info("=" * 50)

    if duplikaty:
        logger.info("\nPrzykłady usuniętych duplikatów (max 10):")
        for i, dup in enumerate(duplikaty[:10]):
            logger.info(f"  {i+1}. {dup[:120]}...")

    if args.dry_run:
        logger.info("\n[DRY RUN] Plik nie został zmieniony.")
    else:
        wynik = "".join(f"{blok}\n\n---\n" for blok in unikalne)
        with open(sciezka, 'w', encoding='utf-8') as f:
            f.write(wynik)
        logger.info(f"\nNadpisano plik: {sciezka}")


if __name__ == "__main__":
    main()
