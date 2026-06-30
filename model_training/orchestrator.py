# -*- coding: utf-8 -*-
"""
Orkiestrator procesów treningowych i testowych modeli (EuroLLM, PLLuM, Bielik).
Obsługuje wszystkie trzy modele dla każdej z domen: opieka | rynek | uokik.

Uruchomienie:
  # Pełny trening wszystkich modeli dla domeny:
  python model_training/orchestrator.py --domain uokik

  # Trening + testy RAG:
  python model_training/orchestrator.py --domain uokik --test

  # Tylko testy RAG, bez treningu (wszystkie modele):
  python model_training/orchestrator.py --domain uokik --test-only

  # Test tylko wybranych modeli (np. pomijamy EuroLLM):
  python model_training/orchestrator.py --domain uokik --test-only --skip-eurollm

  # Retrening EuroLLM, a Bielik/PLLuM bez treningu — dwa kroki:
  python model_training/orchestrator.py --domain uokik --test --skip-bielik --skip-pllum  # 1) trenuje+testuje EuroLLM
  python model_training/orchestrator.py --domain uokik --test-only --skip-eurollm          # 2) testuje Bielik+PLLuM

  # Szybka walidacja okablowania (1 próbka zamiast 100):
  python model_training/orchestrator.py --domain uokik --test-only --dry-run

Uwaga o --skip-*: POMIJA MODEL CAŁKOWICIE (bez treningu i bez testu).
Uwaga o --test-only: same testy RAG, bez treningu (dla modeli nie pominiętych).
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Konfiguracja modeli. Pola {domena} są podstawiane w czasie uruchomienia.
#   trening_domain_arg — czy skrypt treningowy przyjmuje --domain (tylko EuroLLM).
#   Bielik i PLLuM mają osobny skrypt na każdą domenę, więc domeny nie przekazujemy argumentem.
MODELE = [
    {
        "nazwa": "EuroLLM-9B-Instruct",
        "krotka": "eurollm",
        "kolor": "36",
        "trening": "eurollm_new/finetune.py",
        "trening_domain_arg": True,
        "test": "eurollm_new/test_model_rag.py",
        "adapter_env": "EUROLLM_NEW_ADAPTER_PATH",
        "adapter": "eurollm_new/model_{domena}_v5",
    },
    {
        "nazwa": "Llama-PLLuM-8B-instruct",
        "krotka": "pllum",
        "kolor": "35",
        "trening": "pllum_new/finetune_{domena}.py",
        "trening_domain_arg": False,
        "test": "pllum_new/test_model_{domena}_rag.py",
        "adapter_env": "PLLUM_NEW_ADAPTER_PATH",
        "adapter": "pllum_new/model_{domena}_v5",
    },
    {
        "nazwa": "Bielik-11B-v3.0-Instruct",
        "krotka": "bielik",
        "kolor": "34",
        "trening": "bielik_new/finetune_{domena}.py",
        "trening_domain_arg": False,
        "test": "bielik_new/test_model_rag.py",
        "adapter_env": "BIELIK_NEW_ADAPTER_PATH",
        "adapter": "bielik_new/model_{domena}_v5",
    },
]


def sciezka_skryptu(wzgledna: str) -> str:
    """Buduje absolutną ścieżkę względem katalogu model_training."""
    return os.path.join(PROJECT_ROOT, "model_training", *wzgledna.split("/"))


def drukuj_naglowek(tekst: str, kolor: str = "36"):
    """Drukuje ozdobny, kolorowy nagłówek w konsoli."""
    szerokosc = 75
    kreska = "=" * szerokosc
    print(f"\n\033[{kolor}m{kreska}")
    print(f"  {tekst.center(szerokosc - 4)}")
    print(f"{kreska}\033[0m\n")


def uruchom_skrypt(nazwa: str, sciezka: str, argumenty: list[str], srodowisko: dict = None) -> bool:
    """Uruchamia podproces z określonym skryptem, argumentami i środowiskiem."""
    if not os.path.exists(sciezka):
        print(f"\033[1;31m[BŁĄD] {nazwa}: nie znaleziono skryptu: {sciezka}\033[0m\n")
        return False

    cmd = [sys.executable, sciezka] + argumenty

    # Kopiujemy bieżące środowisko systemowe i nakładamy modyfikacje
    env = os.environ.copy()
    if srodowisko:
        env.update(srodowisko)

    print(f"\033[1;33m[URUCHAMIANIE] {nazwa}\033[0m")
    print(f"Polecenie: {' '.join(cmd)}")
    if srodowisko:
        env_vars_str = ", ".join([f"{k}={v}" for k, v in srodowisko.items()])
        print(f"Zmienne środowiskowe: {env_vars_str}")
    print(f"Czas rozpoczęcia: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    t0 = time.time()
    try:
        # Przekazujemy stdout i stderr na żywo do konsoli orkiestratora
        subprocess.run(cmd, check=True, env=env)
        czas_trwania = time.time() - t0
        print(f"\n\033[1;32m[SUKCES] {nazwa} zakończony pomyślnie. (Czas: {czas_trwania:.1f}s)\033[0m\n")
        return True
    except subprocess.CalledProcessError as e:
        czas_trwania = time.time() - t0
        print(f"\n\033[1;31m[BŁĄD] {nazwa} zakończył się niepowodzeniem (kod wyjścia: {e.returncode}). (Czas: {czas_trwania:.1f}s)\033[0m\n")
        return False
    except KeyboardInterrupt:
        print(f"\n\033[1;31m[PRZERWANO] Użytkownik przerwał proces {nazwa}.\033[0m\n")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Orkiestrator sekwencyjnego treningu i testowania EuroLLM, PLLuM oraz Bielik")
    parser.add_argument(
        "--domain",
        type=str,
        choices=["opieka", "rynek", "uokik"],
        default="uokik",
        help="Domena treningowa i testowa (opieka | rynek | uokik)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Tryb dry-run: trening weryfikuje tylko format danych, test używa 1 próbki zamiast 100"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Uruchamia testy RAG po treningu każdego modelu"
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Tylko testy RAG, bez treningu (implikuje --test). Skrót dla pełnego sweepu testów."
    )
    parser.add_argument("--skip-eurollm", action="store_true", help="Pomiń EuroLLM całkowicie (bez treningu i bez testu)")
    parser.add_argument("--skip-pllum", action="store_true", help="Pomiń PLLuM całkowicie (bez treningu i bez testu)")
    parser.add_argument("--skip-bielik", action="store_true", help="Pomiń Bielik całkowicie (bez treningu i bez testu)")

    args = parser.parse_args()

    if args.test_only:
        args.test = True

    drukuj_naglowek("ORKIESTRATOR TRENINGU I TESTOWANIA MODELI", "1;35")
    if args.test_only:
        tryb = "TYLKO TESTY (bez treningu)"
    elif args.dry_run:
        tryb = "DRY-RUN (szybka weryfikacja)"
    else:
        tryb = "PEŁNY PROCES"
    print(f"Parametry uruchomienia:")
    print(f"  Domena:    \033[1;34m{args.domain.upper()}\033[0m")
    print(f"  Tryb:      \033[1;34m{tryb}\033[0m")
    print(f"  Testy RAG: \033[1;34m{'TAK' if args.test else 'NIE'}\033[0m")
    print(f"  Środowisko: {sys.executable}\n")

    statusy = []

    for i, cfg in enumerate(MODELE, 1):
        skip = getattr(args, f"skip_{cfg['krotka']}")
        domena = args.domain
        drukuj_naglowek(f"ETAP {i}/{len(MODELE)}: {cfg['nazwa']}", cfg["kolor"])

        if skip:
            print(f"\033[1;30m[POMINIĘTO MODEL] {cfg['nazwa']} (--skip-{cfg['krotka']}: bez treningu i bez testu)\033[0m\n")
            statusy.append({"etap": cfg['nazwa'], "status": "POMINIĘTO", "czas": 0.0})
            continue

        # --- Trening ---
        sukces = True  # przy --test-only nie trenujemy, więc nie blokujemy testu
        if args.test_only:
            print(f"\033[1;30m[POMINIĘTO TRENING] {cfg['nazwa']} (--test-only)\033[0m\n")
            statusy.append({"etap": f"{cfg['nazwa']} (Trening)", "status": "POMINIĘTO", "czas": 0.0})
        else:
            trening = sciezka_skryptu(cfg["trening"].format(domena=domena))
            argumenty = ["--domain", domena] if cfg["trening_domain_arg"] else []
            if args.dry_run:
                argumenty.append("--dry-run")

            t0 = time.time()
            sukces = uruchom_skrypt(f"{cfg['nazwa']} (Trening)", trening, argumenty)
            statusy.append({
                "etap": f"{cfg['nazwa']} (Trening)",
                "status": "SUKCES" if sukces else "BŁĄD",
                "czas": time.time() - t0,
            })

        # --- Testy RAG ---
        if not args.test:
            continue

        if not sukces:
            print(f"\033[1;31m[POMINIĘTO TEST] {cfg['nazwa']}: trening zakończony błędem.\033[0m\n")
            statusy.append({"etap": f"{cfg['nazwa']} (Testy RAG)", "status": "POMINIĘTO", "czas": 0.0})
            continue

        test = sciezka_skryptu(cfg["test"].format(domena=domena))
        adapter = sciezka_skryptu(cfg["adapter"].format(domena=domena))
        env_vars = {
            cfg["adapter_env"]: adapter,
            "TEST_NUM_QUESTIONS": "1" if args.dry_run else "100",
        }
        t0 = time.time()
        sukces_t = uruchom_skrypt(f"{cfg['nazwa']} (Testy RAG)", test, [], env_vars)
        statusy.append({
            "etap": f"{cfg['nazwa']} (Testy RAG)",
            "status": "SUKCES" if sukces_t else "BŁĄD",
            "czas": time.time() - t0,
        })

    # --- PODSUMOWANIE ORKIESTRACJI ---
    drukuj_naglowek("PODSUMOWANIE URUCHOMIENIA ORKIESTRATORA", "1;32")

    print(f"{'ETAP':35s} | {'STATUS':22s} | {'CZAS WYKONANIA':15s}")
    print("-" * 80)

    laczny_czas = 0.0
    for stat in statusy:
        kolor = "32" if stat["status"] == "SUKCES" else ("31" if stat["status"] == "BŁĄD" else "30")
        status_str = f"\033[{kolor}m{stat['status']:22s}\033[0m"
        print(f"{stat['etap']:35s} | {status_str} | {stat['czas']:.1f}s")
        laczny_czas += stat["czas"]

    print("-" * 80)
    print(f"Łączny czas procesowania: \033[1;36m{laczny_czas:.1f}s\033[0m\n")


if __name__ == "__main__":
    main()
