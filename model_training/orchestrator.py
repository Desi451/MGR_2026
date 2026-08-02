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

  # Retrening Bielik, a EuroLLM/PLLuM bez treningu — dwa kroki:
  python model_training/orchestrator.py --domain uokik --test --skip-eurollm --run-bielik # 1) trenuje+testuje Bielik
  python model_training/orchestrator.py --domain uokik --test-only --skip-bielik          # 2) testuje EuroLLM+PLLuM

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
        choices=["opieka_v2", "rynek", "uokik"],
        default="opieka_v2",
        help="Domena treningowa i testowa (opieka_v2 | rynek | uokik)"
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
    parser.add_argument(
        "--no-series",
        action="store_true",
        help="Wyłącza uruchamianie 3 serii eksperymentalnych (domyślnie uruchamiane)"
    )
    parser.add_argument("--skip-eurollm", action="store_true", help="Pomiń EuroLLM")
    parser.add_argument("--skip-pllum", action="store_true", help="Pomiń PLLuM")
    parser.add_argument("--skip-bielik", action="store_true", help="Pomiń Bielik")
    parser.add_argument("--run-pllum", action="store_true", help="Wsparcie wstecznej kompatybilności (uruchom PLLuM)")
    parser.add_argument("--run-bielik", action="store_true", help="Wsparcie wstecznej kompatybilności (uruchom Bielik)")

    args = parser.parse_args()

    # Domyślnie uruchamiamy wszystkie 3 modele (EuroLLM, PLLuM, Bielik) dla podanej domeny
    args.skip_eurollm = args.skip_eurollm
    args.skip_pllum = args.skip_pllum and not args.run_pllum
    args.skip_bielik = args.skip_bielik and not args.run_bielik
    args.run_series = not args.no_series

    if args.test_only:
        args.test = True

    # Definicje 3 serii eksperymentalnych (parametry wstrzykiwane przez środowisko)
    SERIES_CONFIGS = {
        1: {
            "nazwa": "Seria 1: R=32, Alpha=32, LR=2e-5 (EuroLLM 3e-5), Dropout=0.10, MaxLen=800",
            "suffix": "_v7_s1",
            "env": {
                "FINETUNE_LORA_R": "32",
                "FINETUNE_LORA_ALPHA": "32",
                "FINETUNE_LORA_DROPOUT": "0.10",
                "FINETUNE_LEARNING_RATE": "2e-5",
                "FINETUNE_MAX_SEQ_LENGTH": "800"
            }
        },
        2: {
            "nazwa": "Seria 2: R=32, Alpha=32, LR=1.5e-5 (EuroLLM 2.25e-5), Dropout=0.15, MaxLen=800",
            "suffix": "_v7_s2",
            "env": {
                "FINETUNE_LORA_R": "32",
                "FINETUNE_LORA_ALPHA": "32",
                "FINETUNE_LORA_DROPOUT": "0.15",
                "FINETUNE_LEARNING_RATE": "1.5e-5",
                "FINETUNE_MAX_SEQ_LENGTH": "800"
            }
        },
        3: {
            "nazwa": "Seria 3: R=64, Alpha=64, LR=2e-5 (EuroLLM 3e-5), Dropout=0.10, MaxLen=800",
            "suffix": "_v7_s3",
            "env": {
                "FINETUNE_LORA_R": "64",
                "FINETUNE_LORA_ALPHA": "64",
                "FINETUNE_LORA_DROPOUT": "0.10",
                "FINETUNE_LEARNING_RATE": "2e-5",
                "FINETUNE_MAX_SEQ_LENGTH": "800",
                "FINETUNE_OPTIM": "adamw_8bit"
            }
        }
    }

    drukuj_naglowek("ORKIESTRATOR TRENINGU I TESTOWANIA MODELI", "1;35")
    
    if args.run_series:
        tryb = "TRENING 3 SERII EKSPERYMENTALNYCH"
    elif args.test_only:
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
    series_list = sorted(SERIES_CONFIGS.keys()) if args.run_series else [None]

    for series_num in series_list:
        series_env_base = {}
        series_suffix = ""
        if series_num is not None:
            cfg_series = SERIES_CONFIGS[series_num]
            drukuj_naglowek(f"ROZPOCZĘCIE SERII {series_num}: {cfg_series['nazwa']}", "1;33")
            series_env_base = cfg_series["env"].copy()
            series_suffix = cfg_series["suffix"]

        for i, cfg in enumerate(MODELE, 1):
            skip = getattr(args, f"skip_{cfg['krotka']}")
            domena = args.domain
            
            naglowek_prefix = f"SERIA {series_num} - " if series_num is not None else ""
            drukuj_naglowek(f"{naglowek_prefix}ETAP {i}/{len(MODELE)}: {cfg['nazwa']}", cfg["kolor"])

            if skip:
                print(f"\033[1;30m[POMINIĘTO MODEL] {cfg['nazwa']} (--skip-{cfg['krotka']}: bez treningu i bez testu)\033[0m\n")
                statusy.append({"etap": f"{naglowek_prefix}{cfg['nazwa']}", "status": "POMINIĘTO", "czas": 0.0})
                continue

            # Przygotowanie zmiennych środowiskowych specyficznych dla serii i modelu
            srodowisko = series_env_base.copy()
            if series_num is not None:
                # Dostosowanie uczenia dla EuroLLM (wyższy bazowy współczynnik)
                if cfg["krotka"] == "eurollm":
                    if series_num == 1:
                        srodowisko["FINETUNE_LEARNING_RATE"] = "3e-5"
                    elif series_num == 2:
                        srodowisko["FINETUNE_LEARNING_RATE"] = "2.25e-5"
                    elif series_num == 3:
                        srodowisko["FINETUNE_LEARNING_RATE"] = "3e-5"
                
                # Wyznaczenie unikalnego katalogu wyjściowego
                adapter_name = f"model_{domena}{series_suffix}"
                series_output_dir = os.path.join(PROJECT_ROOT, "model_training", cfg["krotka"] + "_new", adapter_name)
                srodowisko["FINETUNE_OUTPUT_DIR"] = series_output_dir

            # Wymuszenie stabilnego optymalizatora adamw_torch dla modelu Bielik na Windows/RTX 5070 Ti
            if cfg["krotka"] == "bielik":
                srodowisko["FINETUNE_OPTIM"] = "adamw_torch"

            # --- Trening ---
            sukces = True  # przy --test-only nie trenujemy, więc nie blokujemy testu
            if args.test_only:
                print(f"\033[1;30m[POMINIĘTO TRENING] {cfg['nazwa']} (--test-only)\033[0m\n")
                statusy.append({"etap": f"{naglowek_prefix}{cfg['nazwa']} (Trening)", "status": "POMINIĘTO", "czas": 0.0})
            else:
                trening = sciezka_skryptu(cfg["trening"].format(domena=domena))
                argumenty = ["--domain", domena] if cfg["trening_domain_arg"] else []
                if args.dry_run:
                    argumenty.append("--dry-run")

                t0 = time.time()
                sukces = uruchom_skrypt(f"{cfg['nazwa']} (Trening)", trening, argumenty, srodowisko)
                statusy.append({
                    "etap": f"{naglowek_prefix}{cfg['nazwa']} (Trening)",
                    "status": "SUKCES" if sukces else "BŁĄD",
                    "czas": time.time() - t0,
                })

            # --- Testy RAG ---
            if not args.test:
                continue

            if not sukces:
                print(f"\033[1;31m[POMINIĘTO TEST] {cfg['nazwa']}: trening zakończony błędem.\033[0m\n")
                statusy.append({"etap": f"{naglowek_prefix}{cfg['nazwa']} (Testy RAG)", "status": "POMINIĘTO", "czas": 0.0})
                continue

            test = sciezka_skryptu(cfg["test"].format(domena=domena))
            
            # Wskazanie właściwego adaptera (własnego dla danej serii lub domyślnego)
            if series_num is not None:
                adapter = srodowisko["FINETUNE_OUTPUT_DIR"]
            else:
                adapter = sciezka_skryptu(cfg["adapter"].format(domena=domena))
                
            env_vars = {
                cfg["adapter_env"]: adapter,
                "TEST_NUM_QUESTIONS": "1" if args.dry_run else "100",
            }
            # Przekazanie konfiguracji parametrów serii do fazy testu (jeśli konieczne)
            if series_num is not None:
                env_vars.update(series_env_base)
                
            t0 = time.time()
            sukces_t = uruchom_skrypt(f"{cfg['nazwa']} (Testy RAG)", test, [], env_vars)
            statusy.append({
                "etap": f"{naglowek_prefix}{cfg['nazwa']} (Testy RAG)",
                "status": "SUKCES" if sukces_t else "BŁĄD",
                "czas": time.time() - t0,
            })

    # --- PODSUMOWANIE ORKIESTRACJI ---
    drukuj_naglowek("PODSUMOWANIE URUCHOMIENIA ORKIESTRATORA", "1;32")

    print(f"{'ETAP':55s} | {'STATUS':22s} | {'CZAS WYKONANIA':15s}")
    print("-" * 100)

    laczny_czas = 0.0
    for stat in statusy:
        kolor = "32" if stat["status"] == "SUKCES" else ("31" if stat["status"] == "BŁĄD" else "30")
        status_str = f"\033[{kolor}m{stat['status']:22s}\033[0m"
        print(f"{stat['etap']:55s} | {status_str} | {stat['czas']:.1f}s")
        laczny_czas += stat["czas"]

    print("-" * 100)
    print(f"Łączny czas procesowania: \033[1;36m{laczny_czas:.1f}s\033[0m\n")


if __name__ == "__main__":
    main()
