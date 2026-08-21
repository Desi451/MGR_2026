import os
import sys
import json
import glob
import argparse
import subprocess
from typing import Dict, List, Optional

# --- KONFIGURACJA ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVALUATOR_SCRIPT = os.path.join(SCRIPT_DIR, "evaluate_with_scale_openai.py")

BASE_OUTPUT_DIR = "D:/MGR_2026/analytics/evaluation_results"
MODEL_DIRS = {
    "bielik": "D:/MGR_2026/model_training/bielik_new/test_results",
    "pllum": "D:/MGR_2026/model_training/pllum_new/test_results",
    "eurollm": "D:/MGR_2026/model_training/eurollm_new/test_results",
}

DEFAULT_DOMAIN = "opieka_v2"
DEFAULT_JUDGE_MODEL = "gpt-5.4-mini"
DEFAULT_LIMIT = 100
VALID_DOMAINS = ["opieka", "opieka_v2", "rynek", "uokik"]


def find_latest_test_file(domain: str, test_results_dir: str) -> Optional[str]:
    """Zwraca najnowszy (wg timestampu w nazwie) plik test_{domain}_rag_*.json dla danego modelu."""
    matches = glob.glob(os.path.join(test_results_dir, f"test_{domain}_rag_*.json"))
    if not matches:
        return None
    return sorted(matches)[-1]


def expected_output_paths(input_file: str, output_dir: str, judge_model: str) -> Dict[str, str]:
    """Odtwarza nazwy plików wyjściowych generowane przez evaluate_with_scale_openai.py."""
    base_name = os.path.basename(input_file).replace(".json", "")
    safe_model_name = judge_model.replace("/", "_").replace(":", "_")
    return {
        "json": os.path.join(output_dir, f"llm_eval_{base_name}_{safe_model_name}.json"),
        "txt": os.path.join(output_dir, f"llm_eval_{base_name}_{safe_model_name}_report.txt"),
    }


def read_summary(json_path: str) -> str:
    """Wyciąga skrót statystyk z gotowego raportu JSON."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        stats = data.get("statistics", {})
        avg = stats.get("average_level", 0)
        above_4 = stats.get("performance_thresholds", {}).get("above_4", 0)
        conflicts = stats.get("factual_conflicts", {}).get("count", 0)
        failed = stats.get("failed_evaluations", 0)
        return f"śr. {avg:.3f}/5 | ≥4: {above_4}% | konflikty: {conflicts} | błędy API: {failed}"
    except Exception as e:
        return f"nie udało się odczytać statystyk ({e})"


def run_single(model_key: str, input_file: str, output_dir: str, args) -> bool:
    """Uruchamia evaluate_with_scale_openai.py dla jednego modelu i zwraca status powodzenia."""
    cmd = [
        sys.executable,
        EVALUATOR_SCRIPT,
        "-t", model_key,
        "-i", input_file,
        "-o", output_dir,
        "-m", args.model,
        "-l", str(args.limit),
        "--delay", str(args.delay),
    ]
    if args.api_key:
        cmd += ["--api-key", args.api_key]

    print(f"▶️  {' '.join(cmd[1:3])} ... (model: {model_key})")

    # Wymuszamy UTF-8 w procesie potomnym, inaczej emoji wywracają print() na konsoli Windows
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    completed = subprocess.run(cmd, env=env)
    return completed.returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="Batch runner: uruchamia evaluate_with_scale_openai.py dla wielu modeli naraz.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-d", "--domain",
        choices=VALID_DOMAINS,
        default=DEFAULT_DOMAIN,
        help=f"Domena do ewaluacji (domyślnie: {DEFAULT_DOMAIN})",
    )
    parser.add_argument(
        "-t", "--tested-models",
        nargs="+",
        choices=list(MODEL_DIRS.keys()),
        default=list(MODEL_DIRS.keys()),
        help="Które modele ewaluować (domyślnie: bielik pllum eurollm)",
    )
    parser.add_argument("-o", "--output-base-dir", default=BASE_OUTPUT_DIR, help="Katalog bazowy; wyniki trafiają do <base>/<model>")
    parser.add_argument("-m", "--model", default=DEFAULT_JUDGE_MODEL, help=f"Model sędziujący OpenAI (domyślnie: {DEFAULT_JUDGE_MODEL})")
    parser.add_argument("-l", "--limit", type=int, default=DEFAULT_LIMIT, help=f"Liczba pytań na model (domyślnie: {DEFAULT_LIMIT})")
    parser.add_argument("--delay", type=float, default=1.0, help="Opóźnienie między zapytaniami do API (domyślnie 1.0 s)")
    parser.add_argument("--api-key", default=None, help="Klucz API OpenAI (domyślnie z .env: OPENAI_API_KEY)")
    parser.add_argument("--force", action="store_true", help="Nadpisz istniejące raporty (domyślnie są pomijane)")
    parser.add_argument("--dry-run", action="store_true", help="Pokaż tylko plan uruchomienia, bez wywołań API")
    args = parser.parse_args()

    print("=" * 78)
    print(f"BATCH LLM-AS-A-JUDGE | domena: {args.domain} | sędzia: {args.model} | limit: {args.limit}")
    print("=" * 78)

    plan: List[Dict[str, str]] = []
    for model_key in args.tested_models:
        test_dir = MODEL_DIRS[model_key]
        input_file = find_latest_test_file(args.domain, test_dir)
        output_dir = os.path.join(args.output_base_dir, model_key)

        if not input_file:
            print(f"❗️ {model_key:<8} POMINIĘTY – brak pliku test_{args.domain}_rag_*.json w {test_dir}")
            continue

        paths = expected_output_paths(input_file, output_dir, args.model)
        if os.path.exists(paths["json"]) and not args.force:
            print(f"⏭️  {model_key:<8} POMINIĘTY – raport już istnieje ({os.path.basename(paths['json'])}). Użyj --force aby nadpisać.")
            continue

        print(f"✅ {model_key:<8} {os.path.basename(input_file)} → {output_dir}")
        plan.append({"model": model_key, "input": input_file, "output_dir": output_dir, "json": paths["json"]})

    if not plan:
        print("\nNic do zrobienia.")
        return

    total_calls = len(plan) * args.limit
    print(f"\nDo wykonania: {len(plan)} ewaluacji × {args.limit} pytań = ~{total_calls} zapytań do OpenAI.")

    if args.dry_run:
        print("(--dry-run: nic nie uruchamiam)")
        return

    results = []
    for idx, job in enumerate(plan, 1):
        print("\n" + "-" * 78)
        print(f"[{idx}/{len(plan)}] {job['model'].upper()} | {args.domain}")
        print("-" * 78)
        os.makedirs(job["output_dir"], exist_ok=True)
        ok = run_single(job["model"], job["input"], job["output_dir"], args)
        results.append({"model": job["model"], "ok": ok, "json": job["json"]})

    print("\n" + "=" * 78)
    print("PODSUMOWANIE")
    print("=" * 78)
    for r in results:
        if r["ok"] and os.path.exists(r["json"]):
            print(f"✅ {r['model']:<8} {read_summary(r['json'])}")
            print(f"   {r['json']}")
        else:
            print(f"❌ {r['model']:<8} ewaluacja nie zakończyła się poprawnie")


if __name__ == "__main__":
    main()
