# -*- coding: utf-8 -*-
"""
Orkiestrator procesów treningowych i testowych modeli (EuroLLM, PLLuM, Bielik).
Umożliwia sekwencyjne uruchomienie trzech treningów oraz odpowiadających im testów RAG.

Uruchomienie:
  python model_training/orchestrator.py --domain uokik                     # Pełny trening dla uokik
  python model_training/orchestrator.py --domain uokik --test              # Pełny trening + Testy RAG
  python model_training/orchestrator.py --domain uokik --dry-run           # Szybki test poprawności treningu
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

# --- ŚCIEŻKI DO SKRYPTÓW ---
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SKRYPTY = {
    "EuroLLM": os.path.join(PROJECT_ROOT, "model_training", "eurollm_new", "finetune.py"),
    "PLLuM": os.path.join(PROJECT_ROOT, "model_training", "pllum_new", "finetune_uokik.py"),
    "Bielik": os.path.join(PROJECT_ROOT, "model_training", "bielik_new", "finetune.py"),
}

TESTY = {
    "EuroLLM": os.path.join(PROJECT_ROOT, "model_training", "eurollm_new", "test_model_rag.py"),
    "PLLuM": os.path.join(PROJECT_ROOT, "model_training", "pllum_new", "test_model_uokik_rag.py"),
    "Bielik": os.path.join(PROJECT_ROOT, "model_training", "bielik_new", "test_model_rag.py"),
}

def drukuj_naglowek(tekst: str, kolor: str = "36"):
    """Drukuje ozdobny, kolorowy nagłówek w konsoli."""
    szerokosc = 75
    kreska = "=" * szerokosc
    print(f"\n\033[{kolor}m{kreska}")
    print(f"  {tekst.center(szerokosc - 4)}")
    print(f"{kreska}\033[0m\n")

def uruchom_skrypt(nazwa: str, sciezka: str, argumenty: list[str], srodowisko: dict = None) -> bool:
    """Uruchamia podproces z określonym skryptem, argumentami i środowiskiem."""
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
        help="Uruchamia skrypty w trybie dry-run (szybka weryfikacja formatu danych bez pełnego treningu)"
    )
    parser.add_argument(
        "--test", 
        action="store_true", 
        help="Uruchamia testy RAG dla poszczególnych modeli po zakończeniu ich treningu"
    )
    parser.add_argument("--skip-eurollm", action="store_true", help="Pomiń trening EuroLLM")
    parser.add_argument("--skip-pllum", action="store_true", help="Pomiń trening PLLuM")
    parser.add_argument("--skip-bielik", action="store_true", help="Pomiń trening Bielik")
    
    args = parser.parse_args()
    
    drukuj_naglowek("ORKIESTRATOR TRENINGU I TESTOWANIA MODELI", "1;35")
    print(f"Parametry uruchomienia:")
    print(f"  Domena:    \033[1;34m{args.domain.upper()}\033[0m")
    print(f"  Tryb:      \033[1;34m{'DRY-RUN (Szybki test)' if args.dry_run else 'PEŁNY PROCES'}\033[0m")
    print(f"  Testy RAG: \033[1;34m{'TAK' if args.test else 'NIE'}\033[0m")
    print(f"  Środowisko: {sys.executable}\n")
    
    statusy = []
    
    # -------------------------------------------------------------------------
    # 1. EuroLLM
    # -------------------------------------------------------------------------
    sukces_eurollm = True
    if not args.skip_eurollm:
        drukuj_naglowek("ETAP 1/3: EuroLLM-9B-Instruct", "36")
        argumenty = ["--domain", args.domain]
        if args.dry_run:
            argumenty.append("--dry-run")
            
        t_start = time.time()
        sukces_eurollm = uruchom_skrypt("EuroLLM-9B (Trening)", SKRYPTY["EuroLLM"], argumenty)
        statusy.append({
            "etap": "EuroLLM-9B (Trening)", 
            "status": "SUKCES" if sukces_eurollm else "BŁĄD", 
            "czas": time.time() - t_start
        })
    else:
        print("\033[1;30m[POMINIĘTO TRENING] EuroLLM-9B\033[0m")
        statusy.append({"etap": "EuroLLM-9B (Trening)", "status": "POMINIĘTO", "czas": 0.0})
        
    # Testy RAG dla EuroLLM
    if args.test and (args.skip_eurollm or sukces_eurollm):
        drukuj_naglowek("TESTY RAG: EuroLLM-9B-Instruct", "1;36")
        env_vars = {
            "EUROLLM_NEW_ADAPTER_PATH": f"d:/MGR_2026/model_training/eurollm_new/model_{args.domain}_v5",
            "TEST_NUM_QUESTIONS": "1" if args.dry_run else "100"
        }
        t_start_t = time.time()
        sukces_t = uruchom_skrypt("EuroLLM-9B (Testy RAG)", TESTY["EuroLLM"], [], env_vars)
        statusy.append({
            "etap": "EuroLLM-9B (Testy RAG)", 
            "status": "SUKCES" if sukces_t else "BŁĄD", 
            "czas": time.time() - t_start_t
        })
        
    # -------------------------------------------------------------------------
    # 2. PLLuM (Obsługuje wyłącznie domenę uokik!)
    # -------------------------------------------------------------------------
    if args.domain != "uokik":
        if not args.skip_pllum:
            drukuj_naglowek("ETAP 2/3: Llama-PLLuM-8B-instruct", "35")
            print(f"\033[1;33m[INFO] Model PLLuM dedykowany jest wyłącznie dla domeny UOKiK. Pomijam w domenie {args.domain}.\033[0m\n")
            statusy.append({"etap": "PLLuM-8B (Trening)", "status": "POMINIĘTO (inna domena)", "czas": 0.0})
    else:
        sukces_pllum = True
        if not args.skip_pllum:
            drukuj_naglowek("ETAP 2/3: Llama-PLLuM-8B-instruct", "35")
            argumenty = []
            if args.dry_run:
                argumenty.append("--dry-run")
                
            t_start = time.time()
            sukces_pllum = uruchom_skrypt("PLLuM-8B (Trening)", SKRYPTY["PLLuM"], argumenty)
            statusy.append({
                "etap": "PLLuM-8B (Trening)", 
                "status": "SUKCES" if sukces_pllum else "BŁĄD", 
                "czas": time.time() - t_start
            })
        else:
            print("\033[1;30m[POMINIĘTO TRENING] Llama-PLLuM-8B\033[0m")
            statusy.append({"etap": "PLLuM-8B (Trening)", "status": "POMINIĘTO", "czas": 0.0})
            
        # Testy RAG dla PLLuM
        if args.test and (args.skip_pllum or sukces_pllum):
            drukuj_naglowek("TESTY RAG: Llama-PLLuM-8B-instruct", "1;35")
            env_vars = {
                "PLLUM_NEW_ADAPTER_PATH": "d:/MGR_2026/model_training/pllum_new/model_uokik_v5",
                "TEST_NUM_QUESTIONS": "1" if args.dry_run else "100"
            }
            t_start_t = time.time()
            sukces_t = uruchom_skrypt("PLLuM-8B (Testy RAG)", TESTY["PLLuM"], [], env_vars)
            statusy.append({
                "etap": "PLLuM-8B (Testy RAG)", 
                "status": "SUKCES" if sukces_t else "BŁĄD", 
                "czas": time.time() - t_start_t
            })
        
    # -------------------------------------------------------------------------
    # 3. Bielik
    # -------------------------------------------------------------------------
    sukces_bielik = True
    if not args.skip_bielik:
        drukuj_naglowek("ETAP 3/3: Bielik-11B-v3.0-Instruct", "34")
        argumenty = ["--domain", args.domain]
        if args.dry_run:
            argumenty.append("--dry-run")
            
        t_start = time.time()
        sukces_bielik = uruchom_skrypt("Bielik-11B (Trening)", SKRYPTY["Bielik"], argumenty)
        statusy.append({
            "etap": "Bielik-11B (Trening)", 
            "status": "SUKCES" if sukces_bielik else "BŁĄD", 
            "czas": time.time() - t_start
        })
    else:
        print("\033[1;30m[POMINIĘTO TRENING] Bielik-11B\033[0m")
        statusy.append({"etap": "Bielik-11B (Trening)", "status": "POMINIĘTO", "czas": 0.0})
        
    # Testy RAG dla Bielika
    if args.test and (args.skip_bielik or sukces_bielik):
        drukuj_naglowek("TESTY RAG: Bielik-11B-v3.0-Instruct", "1;34")
        env_vars = {
            "BIELIK_NEW_ADAPTER_PATH": f"d:/MGR_2026/model_training/bielik_new/model_{args.domain}_v5",
            "TEST_NUM_QUESTIONS": "1" if args.dry_run else "100"
        }
        t_start_t = time.time()
        sukces_t = uruchom_skrypt("Bielik-11B (Testy RAG)", TESTY["Bielik"], [], env_vars)
        statusy.append({
            "etap": "Bielik-11B (Testy RAG)", 
            "status": "SUKCES" if sukces_t else "BŁĄD", 
            "czas": time.time() - t_start_t
        })
        
    # --- PODSUMOWANIE ORKIESTRACJI ---
    drukuj_naglowek("PODSUMOWANIE URUCHOMIENIA ORKIESTRATORA", "1;32")
    
    print(f"{'ETAP':30s} | {'STATUS':22s} | {'CZAS WYKONANIA':15s}")
    print("-" * 75)
    
    laczny_czas = 0.0
    for stat in statusy:
        kolor = "32" if stat["status"] == "SUKCES" else ("31" if stat["status"] == "BŁĄD" else "30")
        status_str = f"\033[{kolor}m{stat['status']:22s}\033[0m"
        print(f"{stat['etap']:30s} | {status_str} | {stat['czas']:.1f}s")
        laczny_czas += stat["czas"]
        
    print("-" * 75)
    print(f"Łączny czas procesowania: \033[1;36m{laczny_czas:.1f}s\033[0m\n")

if __name__ == "__main__":
    main()

