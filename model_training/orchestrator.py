import argparse
import glob
import os
import subprocess
import sys
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEDZIA = os.path.join(PROJECT_ROOT, "analytics", "TestDatasetOpenAi", "evaluate_with_scale_openai.py")

MODELE = {
    "bielik": {"nazwa": "Bielik-11B-v3.0-Instruct", "kolor": "34",
               "trening": "bielik_new/finetune.py",
               "test": "bielik_new/test_model_rag.py", "domain_arg": True},
    "pllum": {"nazwa": "Llama-PLLuM-8B-instruct", "kolor": "35",
              "trening": "pllum_new/finetune.py",
              "test": "pllum_new/test_model_{domena}_rag.py", "domain_arg": False},
    "eurollm": {"nazwa": "EuroLLM-9B-Instruct", "kolor": "36",
                "trening": "eurollm_new/finetune.py",
                "test": "eurollm_new/test_model_rag.py", "domain_arg": True},
}

DOMENY = ["uokik", "rynek", "opieka_v2"]
LEARNING_RATES = ["2e-5", "3e-5", "4e-5"]

PROTOKOL_TRENINGU = {
    "FINETUNE_LORA_R": "32",
    "FINETUNE_LORA_ALPHA": "32",
    "FINETUNE_LORA_DROPOUT": "0.10",
    "FINETUNE_MAX_SEQ_LENGTH": "800",
    "FINETUNE_WEIGHT_DECAY": "0.05",
    "FINETUNE_OPTIM": "adamw_torch",
    "FINETUNE_MAX_GRAD_NORM": "0.5",
    "FINETUNE_EARLY_STOPPING_THRESHOLD": "0.0001",
}

EVAL_STEPS = {
    "uokik": "15",
    "rynek": "20",
    "opieka_v2": "30",
}


def naglowek(tekst: str, kolor: str = "36"):
    kreska = "=" * 75
    print(f"\n\033[{kolor}m{kreska}")
    print(f"  {tekst.center(71)}")
    print(f"{kreska}\033[0m\n")


def uruchom(nazwa: str, sciezka: str, argumenty: list, srodowisko: dict = None) -> bool:
    if not os.path.exists(sciezka):
        print(f"\033[1;31m[BŁĄD] {nazwa}: nie znaleziono skryptu: {sciezka}\033[0m\n")
        return False

    cmd = [sys.executable, sciezka] + argumenty
    env = os.environ.copy()
    if srodowisko:
        env.update(srodowisko)

    print(f"\033[1;33m[URUCHAMIANIE] {nazwa}\033[0m")
    print(f"Polecenie: {' '.join(cmd)}")
    if srodowisko:
        print(f"Zmienne: {', '.join(f'{k}={v}' for k, v in srodowisko.items())}")
    print(f"Czas rozpoczęcia: {datetime.now():%Y-%m-%d %H:%M:%S}\n")

    try:
        subprocess.run(cmd, check=True, env=env)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n\033[1;31m[BŁĄD] {nazwa}: kod wyjścia {e.returncode}\033[0m\n")
        return False
    except KeyboardInterrupt:
        print(f"\n\033[1;31m[PRZERWANO] {nazwa}\033[0m\n")
        sys.exit(1)


def sciezka_skryptu(wzgledna: str) -> str:
    return os.path.join(PROJECT_ROOT, "model_training", *wzgledna.split("/"))


def najnowszy_wynik(model: str, domena: str) -> str:
    pliki = sorted(glob.glob(os.path.join(
        PROJECT_ROOT, "model_training", f"{model}_new", "test_results",
        f"test_{domena}_rag_*.json")))
    return pliki[-1] if pliki else None


def trenuj(modele: list, domeny: list, statusy: list):
    for lr in LEARNING_RATES:
        naglowek(f"WSPÓŁCZYNNIK UCZENIA {lr}", "1;33")

        for model in modele:
            cfg = MODELE[model]
            for domena in domeny:
                adapter = f"model_{domena}_lr{lr.replace('-', '')}"
                srodowisko = dict(PROTOKOL_TRENINGU)
                srodowisko["FINETUNE_LEARNING_RATE"] = lr
                srodowisko["FINETUNE_EVAL_STEPS"] = EVAL_STEPS[domena]
                srodowisko["FINETUNE_OUTPUT_DIR"] = os.path.join(
                    PROJECT_ROOT, "model_training", f"{model}_new", adapter)

                t0 = time.time()
                sukces = uruchom(f"{cfg['nazwa']} ({domena}, LR={lr}) — trening",
                                 sciezka_skryptu(cfg["trening"]), ["--domain", domena],
                                 srodowisko)
                statusy.append({"etap": f"{model} / {domena} / LR={lr}",
                                "status": "SUKCES" if sukces else "BŁĄD",
                                "czas": time.time() - t0})


def testuj(modele: list, domeny: list, statusy: list, sedzia: bool,
           tylko_sedzia: bool = False):
    for model in modele:
        cfg = MODELE[model]
        for domena in domeny:
            naglowek(f"{cfg['nazwa']} — {domena}", cfg["kolor"])

            if not tylko_sedzia:
                argumenty = ["--domain", domena] if cfg["domain_arg"] else []
                t0 = time.time()
                sukces = uruchom(f"{cfg['nazwa']} ({domena}) — test RAG",
                                 sciezka_skryptu(cfg["test"].format(domena=domena)), argumenty)
                statusy.append({"etap": f"{model} / {domena} / test",
                                "status": "SUKCES" if sukces else "BŁĄD",
                                "czas": time.time() - t0})
                if not sukces:
                    continue

            if not sedzia:
                continue

            wynik = najnowszy_wynik(model, domena)
            if not wynik:
                print(f"\033[1;31m[BŁĄD] brak pliku wyników dla {model}/{domena}\033[0m\n")
                statusy.append({"etap": f"{model} / {domena} / sędzia",
                                "status": "BŁĄD", "czas": 0.0})
                continue

            t0 = time.time()
            sukces = uruchom(f"{cfg['nazwa']} ({domena}) — sędzia", SEDZIA, ["-i", wynik])
            statusy.append({"etap": f"{model} / {domena} / sędzia",
                            "status": "SUKCES" if sukces else "BŁĄD",
                            "czas": time.time() - t0})


def main():
    parser = argparse.ArgumentParser(
        description="Trening siatki 27 przebiegów albo testy RAG z oceną sędziego")
    parser.add_argument("--train", action="store_true",
                        help="Trening: 3 współczynniki uczenia × model × zbiór, protokół zamrożony")
    parser.add_argument("--model", choices=list(MODELE), action="append",
                        help="Ogranicz do wybranych modeli (domyślnie wszystkie)")
    parser.add_argument("--domain", choices=DOMENY, action="append",
                        help="Ogranicz do wybranych zbiorów (domyślnie wszystkie)")
    parser.add_argument("--judge-only", action="store_true",
                        help="Sama ocena sędziego na najnowszych wynikach, bez uruchamiania testów")
    parser.add_argument("--no-judge", action="store_true",
                        help="Same testy RAG, bez oceny sędziego")
    args = parser.parse_args()

    modele = args.model or list(MODELE)
    domeny = args.domain or DOMENY
    statusy = []

    if args.train:
        naglowek("TRENING SIATKI", "1;35")
        print(f"  Modele:  \033[1;34m{', '.join(modele)}\033[0m")
        print(f"  Zbiory:  \033[1;34m{', '.join(domeny)}\033[0m")
        print(f"  LR:      \033[1;34m{', '.join(LEARNING_RATES)}\033[0m")
        print(f"  Przebiegów: \033[1;34m{len(modele) * len(domeny) * len(LEARNING_RATES)}\033[0m\n")
        trenuj(modele, domeny, statusy)
    else:
        naglowek("OCENA SĘDZIEGO" if args.judge_only else "TESTY RAG I OCENA SĘDZIEGO", "1;35")
        print(f"  Modele:  \033[1;34m{', '.join(modele)}\033[0m")
        print(f"  Zbiory:  \033[1;34m{', '.join(domeny)}\033[0m")
        print(f"  Sędzia:  \033[1;34m{'NIE' if args.no_judge else 'TAK'}\033[0m\n")
        testuj(modele, domeny, statusy, not args.no_judge, args.judge_only)

    naglowek("PODSUMOWANIE", "1;32")
    print(f"{'ETAP':40s} | {'STATUS':10s} | CZAS")
    print("-" * 70)
    laczny = 0.0
    for stat in statusy:
        kolor = "32" if stat["status"] == "SUKCES" else "31"
        print(f"{stat['etap']:40s} | \033[{kolor}m{stat['status']:10s}\033[0m | {stat['czas']:.1f}s")
        laczny += stat["czas"]
    print("-" * 70)
    print(f"Łączny czas: \033[1;36m{laczny:.1f}s\033[0m\n")


if __name__ == "__main__":
    main()
