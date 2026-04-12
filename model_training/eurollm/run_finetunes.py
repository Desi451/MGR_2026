# -*- coding: utf-8 -*-
"""
Sekwencyjne uruchomienie obu procesów fine-tuningu (EuroLLM):
    1. finetune_rynek.py  -> model_rynek_v1
    2. finetune_opieka.py -> model_opieka_v1

Każdy trening uruchamiany jako osobny podproces — po zakończeniu pierwszego
automatycznie startuje drugi.
"""

import subprocess
import sys
import os
from datetime import datetime

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

FINETUNE_SCRIPTS = [
    {
        "name": "RYNEK",
        "script": os.path.join(SCRIPTS_DIR, "finetune_rynek.py"),
    },
    {
        "name": "OPIEKA",
        "script": os.path.join(SCRIPTS_DIR, "finetune_opieka.py"),
    },
    {
        "name": "UOKIK",
        "script": os.path.join(SCRIPTS_DIR, "finetune_uokik.py"),
    },
]


def run_finetune(name: str, script: str) -> int:
    """Uruchamia skrypt fine-tuningu jako podproces i streamuje output na bieżąco."""
    print(f"\n{'='*60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] START treningu: {name}")
    print(f"Skrypt: {script}")
    print(f"{'='*60}\n")

    process = subprocess.Popen(
        [PYTHON, script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    for line in process.stdout:
        print(line, end="", flush=True)

    process.wait()

    print(f"\n{'='*60}")
    if process.returncode == 0:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] ZAKOŃCZONO: {name} ✓ (kod={process.returncode})")
    else:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] BŁĄD: {name} ✗ (kod={process.returncode})")
    print(f"{'='*60}\n")

    return process.returncode


def main():
    start_time = datetime.now()
    print(f"\nUruchamiam sekwencyjnie {len(FINETUNE_SCRIPTS)} treningi (EuroLLM)...")
    print(f"Python: {PYTHON}")
    print(f"Start: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    results = []

    for task in FINETUNE_SCRIPTS:
        exit_code = run_finetune(task["name"], task["script"])
        results.append((task["name"], exit_code))

        if exit_code != 0:
            print(f"[UWAGA] Trening {task['name']} zakończył się błędem (kod={exit_code}).")
            print("Kontynuuję z kolejnym treningiem...\n")

    elapsed = datetime.now() - start_time
    print(f"\n{'='*60}")
    print(f"PODSUMOWANIE — łączny czas: {elapsed}")
    print(f"{'='*60}")
    for name, code in results:
        status = "✓ OK" if code == 0 else f"✗ BŁĄD (kod={code})"
        print(f"  {name:10s}: {status}")
    print()


if __name__ == "__main__":
    main()
