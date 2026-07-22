import json
import re
import os
import sys
import logging
import argparse
from tqdm import tqdm  # type: ignore

# run: python D:\MGR_2026\x_Dastaset_pipeline\4.dataset\create_dataset.py uokik

# --- Konfiguracja ---
KATALOG_BAZOWY = os.path.dirname(__file__)
KATALOG_WEJSCIOWY = os.path.join(KATALOG_BAZOWY, '..', '3.Qa', 'output')
KATALOG_WYNIKOWY = os.path.join(KATALOG_BAZOWY, 'output')

DOMENY = {
    "opieka": {"input": "dataset_opieka.txt", "output_prefix": "dataset_opieka"},
    "opieka_v2": {"input": "dataset_opieka_v2.txt", "output_prefix": "dataset_opieka_v2"},
    #"rynek":  {"input": "dataset_rynek.txt",  "output_prefix": "dataset_rynek"},
    #"uokik": {"input": "dataset_uokik.txt",  "output_prefix": "dataset_uokik"},
}

# System prompt per domena (ChatML, QLoRA) — zgodny ze skryptami treningowymi finetune_*.py.
# Źródło prawdy: prompt, którym faktycznie trenowano modele w danej domenie.
SYSTEM_PROMPTS = {
    "uokik": "Jesteś asystentem specjalizującym się w obsłudze platformy informacyjnej Urzędu Ochrony Konkurencji i Konsumentów (UOKiK). "
             "Twoim zadaniem jest udzielanie precyzyjnych, rzeczowych odpowiedzi na pytania dotyczące wymagań funkcjonalnych systemu, "
             "treści serwisu oraz informacji z zakresu ochrony konsumentów i konkurencji.",

    "rynek": "Jesteś ekspertem inżynierii wymagań i analizy systemowej. Odpowiadaj na pytania ściśle na podstawie kontekstu. Bezwzględnie przestrzegaj zasad:\n"
             "1. **Faktyczność**: Nie dodawaj interpretacji ani informacji spoza tekstu.\n"
             "2. **Bezpośredniość**: Odpowiedz krótko i wprost, bez zwrotów wprowadzających (np. \"Na podstawie tekstu...\", \"Zgodnie z...\").\n"
             "3. **Obsługa braku danych**: Jeśli w kontekście nie ma odpowiedzi, napisz wyłącznie: 'Dostarczone wymagania funkcjonalne nie precyzują tych informacji.'",

    "opieka": "Jesteś asystentem administracyjnym specjalizującym się w obsłudze systemu Opieka Urzędu Miasta Krakowa. Odpowiadaj na pytania ściśle na podstawie kontekstu. Bezwzględnie przestrzegaj zasad:\n"
              "1. **Faktyczność**: Nie dodawaj interpretacji ani informacji spoza tekstu.\n"
              "2. **Bezpośredniość**: Odpowiedz krótko i wprost, bez zwrotów wprowadzających (np. \"Na podstawie tekstu...\", \"Zgodnie z...\").\n"
              "3. **Obsługa braku danych**: Jeśli w kontekście nie ma odpowiedzi, napisz wyłącznie: 'Dostarczone wymagania funkcjonalne nie precyzują tych informacji.'",

    "opieka_v2": "Jesteś asystentem administracyjnym specjalizującym się w obsłudze systemu Opieka Urzędu Miasta Krakowa. Odpowiadaj na pytania ściśle na podstawie kontekstu. Bezwzględnie przestrzegaj zasad:\n"
                 "1. **Faktyczność**: Nie dodawaj interpretacji ani informacji spoza tekstu.\n"
                 "2. **Bezpośredniość**: Odpowiedz krótko i wprost, bez zwrotów wprowadzających (np. \"Na podstawie tekstu...\", \"Zgodnie z...\").\n"
                 "3. **Obsługa braku danych**: Jeśli w kontekście nie ma odpowiedzi, napisz wyłącznie: 'Dostarczone wymagania funkcjonalne nie precyzują tych informacji.'",
}

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(KATALOG_BAZOWY, "create_dataset.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# === PARSOWANIE ARGUMENTÓW ===

def parsuj_argumenty():
    """Parsowanie argumentów wiersza poleceń — wybór domeny."""
    parser = argparse.ArgumentParser(
        description="Konwersja par QA do formatów treningowych (JSONL ChatML, TXT)"
    )
    parser.add_argument(
        "domena",
        choices=DOMENY.keys(),
        help="Domena do przetworzenia (opieka / rynek / uokik)"
    )
    return parser.parse_args()


# === EKSTRAKCJA I PRZETWARZANIE ===

def ekstrakcja_par_qa(sciezka_pliku):
    """
    Wczytuje plik tekstowy z parami QA i ekstrahuje kontekst, pytanie, odpowiedź.
    Deduplikacja powinna być wykonana WCZEŚNIEJ skryptem delete_duplitactes.py.
    """
    if not os.path.exists(sciezka_pliku):
        logger.error(f"Plik wejściowy '{sciezka_pliku}' nie został znaleziony.")
        return []

    with open(sciezka_pliku, 'r', encoding='utf-8') as f:
        content = f.read()

    logger.info(f"Wczytano plik: {sciezka_pliku} ({len(content)} bajtów)")

    # Podział na bloki na podstawie separatora '---'
    blocks = re.split(r'\n---\n', content)

    pary = []

    for block in tqdm(blocks, desc="Ekstrakcja bloków"):
        block = block.strip()
        if not block:
            continue

        # Ekstrakcja kontekstu (jeśli istnieje)
        context_match = re.search(r'Kontekst:\s*(.*?)(?=Pytanie:|$)', block, re.DOTALL)
        block_context = context_match.group(1).strip() if context_match else ""

        # Znalezienie par Pytanie-Odpowiedź
        qa_pairs = re.findall(
            r'Pytanie:\s*(.*?)\s*Odpowiedź:\s*(.*?)(?=\s*Pytanie:|$)',
            block, re.DOTALL
        )

        if not qa_pairs:
            continue

        for question, answer in qa_pairs:
            clean_q = question.strip()
            # Usuwanie artefaktów z odpowiedzi (numeracja, markdown)
            clean_a = re.sub(
                r'^\s*\*\*Pytanie\s*\d+:\*\*\s*', '',
                answer.strip(), flags=re.IGNORECASE
            ).strip()

            if clean_q and clean_a:
                pary.append({
                    "context": block_context,
                    "question": clean_q,
                    "answer": clean_a
                })

    return pary


# === ZAPIS DO FORMATÓW TRENINGOWYCH ===

def zapisz_jsonl_chatml(pary, sciezka, system_prompt, z_kontekstem=False):
    """
    Zapisuje pary QA w formacie JSONL ChatML (kompatybilny z QLoRA).
    Format: system + user + assistant
    """
    os.makedirs(os.path.dirname(sciezka), exist_ok=True)

    with open(sciezka, 'w', encoding='utf-8') as f:
        for para in pary:
            # Treść wiadomości użytkownika
            if z_kontekstem and para["context"]:
                user_content = (
                    f"Na podstawie poniższego kontekstu, odpowiedz na pytanie.\n\n"
                    f"Kontekst:\n{para['context']}\n\n"
                    f"Pytanie: {para['question']}"
                )
            else:
                user_content = para["question"]

            json_obj = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": para["answer"]}
                ]
            }
            f.write(json.dumps(json_obj, ensure_ascii=False) + '\n')

    logger.info(f"  JSONL {'(z kontekstem)' if z_kontekstem else '(bez kontekstu)'}: "
                f"{len(pary)} par -> {sciezka}")


def zapisz_txt(pary, sciezka):
    """Zapisuje pary QA w czytelnym formacie TXT."""
    os.makedirs(os.path.dirname(sciezka), exist_ok=True)

    with open(sciezka, 'w', encoding='utf-8') as f:
        for i, para in enumerate(pary):
            f.write(f"Pytanie: {para['question']}\n")
            f.write(f"Odpowiedź: {para['answer']}\n")
            if i < len(pary) - 1:
                f.write("---\n")

    logger.info(f"  TXT: {len(pary)} par -> {sciezka}")


# === STATYSTYKI JAKOŚCIOWE ===

def raportuj_statystyki(pary):
    """Generuje raport jakościowy datasetu."""
    if not pary:
        logger.warning("Brak par do analizy statystycznej.")
        return

    dlugosci_pytan = [len(p["question"].split()) for p in pary]
    dlugosci_odpowiedzi = [len(p["answer"].split()) for p in pary]
    pary_z_kontekstem = sum(1 for p in pary if p["context"])

    logger.info("")
    logger.info("=" * 60)
    logger.info("RAPORT JAKOSCIOWY DATASETU")
    logger.info("=" * 60)
    logger.info(f"  Par QA ogolem:                    {len(pary)}")
    logger.info(f"  Par z kontekstem:                  {pary_z_kontekstem}")
    logger.info(f"  Par bez kontekstu:                 {len(pary) - pary_z_kontekstem}")
    logger.info(f"  Sr. dlugosc pytania:               {sum(dlugosci_pytan)/len(dlugosci_pytan):.1f} slow")
    logger.info(f"  Sr. dlugosc odpowiedzi:            {sum(dlugosci_odpowiedzi)/len(dlugosci_odpowiedzi):.1f} slow")
    logger.info(f"  Min/Max odpowiedz:                 {min(dlugosci_odpowiedzi)}/{max(dlugosci_odpowiedzi)} slow")
    logger.info("=" * 60)


# === GŁÓWNY SKRYPT ===

def main():
    """Główna funkcja — konwersja QA do formatów treningowych JSONL ChatML."""
    args = parsuj_argumenty()

    konfiguracja = DOMENY[args.domena]
    system_prompt = SYSTEM_PROMPTS[args.domena]
    plik_wejsciowy = os.path.join(KATALOG_WEJSCIOWY, konfiguracja["input"])
    prefix = konfiguracja["output_prefix"]

    # Ścieżki wyjściowe
    sciezka_jsonl = os.path.join(KATALOG_WYNIKOWY, 'jsonl', f'{prefix}.jsonl')
    sciezka_jsonl_ctx = os.path.join(KATALOG_WYNIKOWY, 'jsonl_with_context', f'{prefix}_with_ctx.jsonl')
    sciezka_txt = os.path.join(KATALOG_WYNIKOWY, 'txt', f'{prefix}_cleaned.txt')

    logger.info(f"=== Create Dataset: domena '{args.domena}' ===")
    logger.info(f"Wejscie:  {plik_wejsciowy}")
    logger.info(f"Wyjscie:  {KATALOG_WYNIKOWY}/")

    # 1. Ekstrakcja par QA
    pary = ekstrakcja_par_qa(plik_wejsciowy)
    if not pary:
        logger.error("Nie znaleziono zadnych par QA. Przerywam.")
        sys.exit(1)

    logger.info(f"Wyekstrahowano {len(pary)} par QA")

    # 2. Zapis do formatów treningowych
    zapisz_jsonl_chatml(pary, sciezka_jsonl, system_prompt, z_kontekstem=False)
    zapisz_jsonl_chatml(pary, sciezka_jsonl_ctx, system_prompt, z_kontekstem=True)
    zapisz_txt(pary, sciezka_txt)

    # 3. Raport
    raportuj_statystyki(pary)

    logger.info("\nGotowe!")


if __name__ == "__main__":
    main()
