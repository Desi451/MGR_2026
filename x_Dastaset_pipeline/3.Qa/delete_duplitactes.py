import os
import re
import sys
import logging
import argparse
from tqdm import tqdm  # type: ignore

# run: python D:\MGR_2026\xxxxxxxxxxxDastaset_pipeline\3.Qa\delete_duplitactes.py uokik

# --- Konfiguracja ---
KATALOG_BAZOWY = os.path.dirname(__file__)
KATALOG_QA = os.path.join(KATALOG_BAZOWY, 'output')

DOMENY = {
    "opieka": "dataset_opieka.txt",
    "opieka_v2": "dataset_opieka_v2.txt",
    "rynek":  "dataset_rynek.txt",
    "uokik": "dataset_uokik.txt",
}

# Próg podobieństwa Jaccard (0.0 - 1.0) — szybki i skuteczny
PROG_JACCARD = 0.75

# --- Logging ---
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


# === PARSOWANIE ARGUMENTÓW ===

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


# === SZYBKA DEDUPLIKACJA JACCARD ===

def wyodrebnij_pytanie(blok):
    """Wyciąga tekst pytania z bloku QA."""
    match = re.search(r'Pytanie:\s*(.*?)(?:\n\n|\nOdpowied)', blok, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def normalizuj(tekst):
    """Normalizacja: lowercase, usunięcie interpunkcji, podział na słowa."""
    tekst = tekst.lower()
    tekst = re.sub(r'[^\w\s]', '', tekst)
    return set(tekst.split())


def jaccard(set_a, set_b):
    """Szybka miara Jaccard: |A∩B| / |A∪B|"""
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def deduplikuj_bloki(bloki, prog):
    """
    Deduplikacja bloków QA na podstawie Jaccard similarity pytań.
    Złożoność: O(n × m) gdzie m = liczba unikalnych (rośnie wolniej niż n).
    Znacznie szybsze niż SequenceMatcher dla dużych zbiorów.
    """
    unikalne_bloki = []
    unikalne_sety = []  # przechowujemy sety słów dla szybkiego porównania
    duplikaty = []

    for blok in tqdm(bloki, desc="Deduplikacja"):
        pytanie = wyodrebnij_pytanie(blok)
        if not pytanie:
            unikalne_bloki.append(blok)  # zachowaj bloki bez pytania
            continue

        zbior_slow = normalizuj(pytanie)

        # Sprawdź czy jest duplikatem
        jest_dup = False
        for widziany_set in unikalne_sety:
            if jaccard(zbior_slow, widziany_set) >= prog:
                jest_dup = True
                duplikaty.append(pytanie)
                break

        if not jest_dup:
            unikalne_bloki.append(blok)
            unikalne_sety.append(zbior_slow)

    return unikalne_bloki, duplikaty


# === GŁÓWNY SKRYPT ===

def main():
    args = parsuj_argumenty()

    nazwa_pliku = DOMENY[args.domena]
    sciezka = os.path.join(KATALOG_QA, nazwa_pliku)

    if not os.path.exists(sciezka):
        logger.error(f"Plik nie istnieje: {sciezka}")
        sys.exit(1)

    # Wczytaj plik
    with open(sciezka, 'r', encoding='utf-8') as f:
        content = f.read()

    logger.info(f"=== Deduplikacja: {nazwa_pliku} ===")
    logger.info(f"Próg Jaccard: {args.prog}")

    # Podziel na bloki
    bloki = [b.strip() for b in re.split(r'\n---\n', content) if b.strip()]
    logger.info(f"Bloków przed deduplikacją: {len(bloki)}")

    # Deduplikuj
    unikalne, duplikaty = deduplikuj_bloki(bloki, args.prog)

    # Raport
    logger.info("")
    logger.info("=" * 50)
    logger.info(f"  Przed:    {len(bloki)} par QA")
    logger.info(f"  Po:       {len(unikalne)} par QA")
    logger.info(f"  Usunięto: {len(duplikaty)} duplikatów ({len(duplikaty)/len(bloki)*100:.1f}%)")
    logger.info("=" * 50)

    # Pokaż przykłady duplikatów
    if duplikaty:
        logger.info("\nPrzykłady usuniętych duplikatów (max 10):")
        for i, dup in enumerate(duplikaty[:10]):
            logger.info(f"  {i+1}. {dup[:120]}...")

    # Zapis (nadpisanie oryginału)
    if args.dry_run:
        logger.info("\n[DRY RUN] Plik nie został zmieniony.")
    else:
        wynik = "\n\n---\n".join(unikalne) + "\n"
        with open(sciezka, 'w', encoding='utf-8') as f:
            f.write(wynik)
        logger.info(f"\n✅ Nadpisano plik: {sciezka}")


if __name__ == "__main__":
    main()
