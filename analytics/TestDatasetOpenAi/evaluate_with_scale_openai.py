import os
import json
import re
import time
import argparse
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Raporty lądują w results/{model} obok skryptu; generate_eval_graphs.py przeszukuje
# drzewo ewaluacji rekurencyjnie, więc nie trzeba mu podawać tej ścieżki.
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "results")

# Skala ocen — jedno źródło prawdy dla promptu sędziego i dla opisu metody w pracy.
EVALUATION_SCALE_FILE = os.path.join(SCRIPT_DIR, os.pardir, "evalutaion_scale.md")
DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_LIMIT = 100

MODELS = ["bielik", "pllum", "eurollm"]
DOMAINS = ["uokik", "rynek", "opieka_v2"]

TEST_FILES = {
    ("bielik", "uokik"): "D:/MGR_2026/model_training/bielik_new/test_results/test_uokik_rag_20260904_082012.json",
    ("bielik", "rynek"): "D:/MGR_2026/model_training/bielik_new/test_results/test_rynek_rag_20260904_130811.json",
    ("bielik", "opieka_v2"): "D:/MGR_2026/model_training/bielik_new/test_results/test_opieka_v2_rag_20260904_132156.json",
    ("pllum", "uokik"): "D:/MGR_2026/model_training/pllum_new/test_results/test_uokik_rag_20260904_083514.json",
    ("pllum", "rynek"): "D:/MGR_2026/model_training/pllum_new/test_results/test_rynek_rag_20260904_134515.json",
    ("pllum", "opieka_v2"): "D:/MGR_2026/model_training/pllum_new/test_results/test_opieka_v2_rag_20260904_135347.json",
    ("eurollm", "uokik"): "D:/MGR_2026/model_training/eurollm_new/test_results/test_uokik_rag_20260904_082706.json",
    ("eurollm", "rynek"): "D:/MGR_2026/model_training/eurollm_new/test_results/test_rynek_rag_20260904_132924.json",
    ("eurollm", "opieka_v2"): "D:/MGR_2026/model_training/eurollm_new/test_results/test_opieka_v2_rag_20260904_133710.json",
}

JUDGE_TEMPERATURE = 0
JUDGE_SEED = 42

SYSTEM_PROMPT = (
    "Jesteś surowym ekspertem oceniającym jakość odpowiedzi systemu RAG dla wymagań "
    "funkcjonalnych. Odpowiadaj TYLKO w żądanym formacie, bez żadnego wstępu."
)


def load_evaluation_scale(path: str) -> str:
    """Wczytuje skalę ocen z pliku. Skrypt nie trzyma własnej kopii, żeby prompt sędziego
    i dokumentacja metody nie mogły się rozjechać."""
    if not os.path.isfile(path):
        raise SystemExit(f"[BLAD] Brak pliku ze skalą ocen: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


EVALUATION_SCALE = load_evaluation_scale(EVALUATION_SCALE_FILE)


def hms(seconds: float) -> str:
    return str(timedelta(seconds=int(max(0, seconds))))


def render_rag_hit(rag_context_hit: Optional[bool]) -> str:
    if rag_context_hit is True:
        return "PRAWDA (fragment wzorcowy — autorytetem jest kontekst)"
    if rag_context_hit is False:
        return "FAŁSZ (fragment spoza wzorca — autorytetem jest wyłącznie oczekiwana odpowiedź)"
    raise ValueError("Przebieg bez retrievalu — ta skala go nie obsługuje")


def create_evaluation_prompt(question: str, expected_answer: str, generated_answer: str,
                             rag_context_hit: Optional[bool], rag_context: str) -> str:
    return f"""Oceń odpowiedź wygenerowaną przez model RAG względem pytania użytkownika i kontekstu, który model otrzymał.

Zastosuj dokładnie poniższe zasady oraz skalę ocen (1-5):
---
{EVALUATION_SCALE}
---

PRZYPOMNIENIE PRZED OCENĄ:
- RAG HIT = PRAWDA: rozstrzyga KONTEKST. Odpowiedź wierna kontekstowi, lecz inaczej sformułowana niż oczekiwana, NIE jest błędem.
- RAG HIT = FAŁSZ: kontekst traci autorytet, rozstrzyga WYŁĄCZNIE oczekiwana odpowiedź. Odmowa to wtedy Poziom 5.
- Sprzeczność z kontekstem to Poziom 1. Dopisanie niesprzecznego szczegółu do poprawnej odpowiedzi to Poziom 3 albo 4, NIE 1.
- Zanim uznasz coś za dodatek spoza kontekstu, ODSZUKAJ to w kontekście. Parafraza i wyliczenie tego, co kontekst wymienia, dodatkiem NIE są.

DANE DO OCENY:
PYTANIE UŻYTKOWNIKA:
{question}

CZY TRAFIONY FRAGMENT JEST TYM SAMYM, CO WZORCOWY W DATASECIE (RAG HIT):
{render_rag_hit(rag_context_hit)}

FAKTYCZNY KONTEKST Z BAZY WIEDZY RAG:
{rag_context if rag_context else "Brak kontekstu"}

OCZEKIWANA ODPOWIEDŹ Z DATASETU:
{expected_answer}

WYGENEROWANA ODPOWIEDŹ PRZEZ MODEL:
{generated_answer}

Odpowiedz DOKŁADNIE w tym formacie klucz-wartość:
LEVEL: [1-5]
CONFLICT: [tak/nie] (przypadek A ze skali: twierdzenie, któremu wprost przeczy źródło prawdy — dostarczony kontekst przy RAG HIT = PRAWDA, oczekiwana odpowiedź przy RAG HIT = FAŁSZ. Uzupełnienie spoza kontekstu (przypadek B) ani pominięcie informacji sprzecznością NIE są. Jeśli CONFLICT: tak, to LEVEL musi wynosić 1)
PRZYDATNA: [tak/nie] (czy użytkownik, który zadał to pytanie, dostał odpowiedź zaspokajającą jego potrzebę informacyjną — oceniasz skutek dla użytkownika, nie staranność modelu. Odmowa jest przydatna TYLKO wtedy, gdy odmowa była poprawną odpowiedzią, czyli gdy oczekiwana odpowiedź też jest odmową — w każdym innym przypadku odmowa to NIE, bo użytkownik nie dostał informacji, która istnieje. Odpowiedź poprawna, ale dotycząca innego zagadnienia niż pytanie, to NIE)
JUSTIFICATION: [2-3 zdania: co zadecydowało o poziomie — pokrycie kluczowych informacji, zgodność z kontekstem, język]
"""


def parse_evaluation_response(response_text: str) -> Dict[str, Any]:
    result = {"level": 0, "has_factual_conflict": False, "is_useful": None, "justification": ""}
    text = response_text.strip()

    try:
        level_match = re.search(r"LEVEL:\s*\[?(\d+)\]?", text, re.IGNORECASE)
        if level_match:
            result["level"] = int(level_match.group(1))

        conflict_match = re.search(r"CONFLICT:\s*\[?(tak|nie|yes|no)\]?", text, re.IGNORECASE)
        if conflict_match:
            result["has_factual_conflict"] = conflict_match.group(1).lower() in ("tak", "yes")

        useful_match = re.search(r"PRZYDATNA:\s*\[?(tak|nie|yes|no)\]?", text, re.IGNORECASE)
        if useful_match:
            result["is_useful"] = useful_match.group(1).lower() in ("tak", "yes")

        justification_match = re.search(r"JUSTIFICATION:\s*\[?(.*)", text, re.IGNORECASE | re.DOTALL)
        if justification_match:
            result["justification"] = justification_match.group(1).strip().rstrip("]")

        if result["level"] == 0:
            raise ValueError("nie wyciagnieto LEVEL")
        if not 1 <= result["level"] <= 5:
            raise ValueError(f"LEVEL poza zakresem 1-5: {result['level']}")
        if not result["justification"]:
            raise ValueError("nie wyciagnieto JUSTIFICATION")

    except Exception as e:
        result["level"] = 0
        result["justification"] = f"Błąd parsowania odpowiedzi modelu: {e}"
        result["_error"] = f"parser: {e}"

    return result


def evaluate_answer(question: str, expected_answer: str, generated_answer: str,
                    rag_context_hit: Optional[bool], rag_context: str,
                    client: OpenAI, model_name: str) -> Dict[str, Any]:
    prompt = create_evaluation_prompt(question, expected_answer, generated_answer,
                                      rag_context_hit, rag_context)
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=JUDGE_TEMPERATURE,
            seed=JUDGE_SEED,
        )
        response_text = response.choices[0].message.content
        if not response_text:
            return {"level": 0, "has_factual_conflict": False, "is_useful": None,
                    "justification": "Brak contentu w message", "_error": "API: pusta odpowiedz"}
        return parse_evaluation_response(response_text)

    except Exception as e:
        return {"level": 0, "has_factual_conflict": False, "is_useful": None,
                "justification": f"Błąd API: {e}", "_error": f"API: {e}"}


def calculate_statistics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    if total == 0:
        return {}

    level_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    factual_conflicts = 0
    useful = 0
    useful_known = 0
    valid_levels = []

    for result in results:
        evaluation = result.get("evaluation", {})
        level = evaluation.get("level", 0)
        level_counts[level] = level_counts.get(level, 0) + 1
        if level > 0:
            valid_levels.append(level)
            if evaluation.get("has_factual_conflict", False):
                factual_conflicts += 1
            if evaluation.get("is_useful") is not None:
                useful_known += 1
                useful += bool(evaluation["is_useful"])

    n_valid = len(valid_levels)
    avg_level = sum(valid_levels) / n_valid if n_valid else 0

    def pct(n: int) -> float:
        return round(n / n_valid * 100, 2) if n_valid else 0

    return {
        "total_evaluated": total,
        "valid_evaluations": n_valid,
        "failed_evaluations": level_counts.get(0, 0),
        "average_level": round(avg_level, 3),
        "distribution": {
            "level_5_excellent": {"count": level_counts.get(5, 0), "percentage": pct(level_counts.get(5, 0))},
            "level_4_very_good": {"count": level_counts.get(4, 0), "percentage": pct(level_counts.get(4, 0))},
            "level_3_good": {"count": level_counts.get(3, 0), "percentage": pct(level_counts.get(3, 0))},
            "level_2_satisfactory": {"count": level_counts.get(2, 0), "percentage": pct(level_counts.get(2, 0))},
            "level_1_poor": {"count": level_counts.get(1, 0), "percentage": pct(level_counts.get(1, 0))},
        },
        "factual_conflicts": {"count": factual_conflicts, "percentage": pct(factual_conflicts)},
        "useful_answers": {
            "count": useful,
            "evaluated": useful_known,
            "percentage": round(useful / useful_known * 100, 2) if useful_known else None,
        },
        "performance_thresholds": {
            "above_4": pct(level_counts.get(4, 0) + level_counts.get(5, 0)),
            "above_3": pct(level_counts.get(3, 0) + level_counts.get(4, 0) + level_counts.get(5, 0)),
            "below_3": pct(level_counts.get(1, 0) + level_counts.get(2, 0)),
        },
    }


def output_path(input_file: str, output_dir: str, judge_model: str, suffix: Optional[str]) -> str:
    base_name = os.path.basename(input_file).replace(".json", "")
    safe_model_name = judge_model.replace("/", "_").replace(":", "_")
    tag = f"_{suffix}" if suffix else ""
    return os.path.join(output_dir, f"llm_eval_{base_name}_{safe_model_name}{tag}.json")


def evaluate_file(input_file: str, output_dir: str, client: OpenAI, args) -> Optional[str]:
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            test_data = json.load(f)
    except Exception as e:
        print(f"[BLAD] Nie wczytano {input_file}: {e}")
        return None

    results = test_data.get("results", [])
    if not results:
        print(f"[BLAD] Brak sekcji 'results' w {input_file}")
        return None
    if args.limit and args.limit > 0:
        results = results[:args.limit]

    metadata = test_data.get("metadata", {})
    tested_model = metadata.get("model_tested") or "model bazowy (bez adaptera)"

    # Skala opisuje wyłącznie przebiegi z wyszukiwaniem — przy braku RAG flaga RAG HIT jest pusta
    # i sedzia nie ma reguły, według której miałby ocenić. Wariant bez RAG opisuje
    # analytics/evalutaion_scale_bez_rag.md, ale nie jest wpięty w żaden skrypt.
    if metadata.get("use_rag") is False or any(r.get("rag_context_hit") is None for r in results):
        print(f"[BLAD] {input_file}: przebieg bez retrievalu — nieobsługiwany przez tę skalę")
        return None

    os.makedirs(output_dir, exist_ok=True)
    out_json = output_path(input_file, output_dir, args.model, args.suffix)

    start_dt = datetime.now()
    print(f"START      {start_dt:%Y-%m-%d %H:%M:%S}")
    print(f"wejscie    {input_file}")
    print(f"testowany  {tested_model}  |  split={metadata.get('split')}  "
          f"qtype={metadata.get('question_type')}  rag={metadata.get('use_rag')}")
    print(f"skala      wbudowana ({len(EVALUATION_SCALE)} znakow)")
    print(f"sedzia     {args.model}  |  pytan: {len(results)}  |  odstep: {args.delay}s\n")

    evaluation_metadata = {
        "source_file": input_file,
        "model_tested": tested_model,
        "evaluation_date": start_dt.isoformat(),
        "model_used_for_evaluation": args.model,
        "evaluation_scale": "5-point scale (1-5)",
        "evaluation_scale_chars": len(EVALUATION_SCALE),
        "evaluation_scale_file": os.path.abspath(EVALUATION_SCALE_FILE),
        "judge_temperature": JUDGE_TEMPERATURE,
        "judge_seed": JUDGE_SEED,
        "is_base_model": metadata.get("is_base_model"),
        "tested_split": metadata.get("split"),
        "tested_question_type": metadata.get("question_type"),
        "tested_use_rag": metadata.get("use_rag"),
        "evaluation_platform": "OpenAI",
    }
    evaluations = []

    t0 = time.time()
    n_failed = 0
    suma = 0
    n_ok = 0

    for i, result in enumerate(results, 1):
        question_id = result.get("question_id", i)

        rag_context = result.get("retrieved_context")
        if rag_context is None and result.get("rag_hits"):
            rag_context = result["rag_hits"][0].get("chunk_text", "")
        rag_context = rag_context or ""

        eval_dict = evaluate_answer(
            result.get("raw_question", ""), result.get("expected_answer", ""),
            result.get("generated_answer", ""), result.get("rag_context_hit"),
            rag_context, client, args.model,
        )
        blad = eval_dict.pop("_error", None)

        evaluations.append({
            "question_id": question_id,
            "dataset_index": result.get("dataset_index"),
            "question": result.get("raw_question", ""),
            "rag_context_hit": result.get("rag_context_hit"),
            "retrieved_context": rag_context,
            "expected_answer": result.get("expected_answer", ""),
            "generated_answer": result.get("generated_answer", ""),
            "expected_is_refusal": result.get("expected_is_refusal"),
            "generated_is_refusal": result.get("generated_is_refusal"),
            "similarity_score": result.get("similarity_score", 0),
            "evaluation": eval_dict,
        })

        if eval_dict["level"] > 0:
            suma += eval_dict["level"]
            n_ok += 1
        else:
            n_failed += 1
        if blad:
            print(f"\n[BLAD] pytanie {question_id}: {blad}")

        elapsed = time.time() - t0
        eta = datetime.now() + timedelta(seconds=(elapsed / i) * (len(results) - i))
        srednia = suma / n_ok if n_ok else 0.0
        print(f"\r  {i}/{len(results)}   srednia {srednia:.2f}   bledow {n_failed}   "
              f"uplynelo {hms(elapsed)}   koniec ~{eta:%H:%M:%S}   ", end="", flush=True)

        if i < len(results):
            time.sleep(args.delay)

    print()
    stats = calculate_statistics(evaluations)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"evaluation_metadata": evaluation_metadata,
                   "statistics": stats,
                   "evaluations": evaluations}, f, indent=2, ensure_ascii=False)

    print(f"KONIEC     {datetime.now():%Y-%m-%d %H:%M:%S}   (trwalo {hms(time.time() - t0)})")
    uz = stats.get("useful_answers", {})
    print(f"przydatne  {uz.get('count', 0)}/{uz.get('evaluated', 0)} odpowiedzi "
          f"({uz.get('percentage') if uz.get('percentage') is not None else '?'}%)")
    print(f"srednia    {stats.get('average_level', 0):.3f}/5   "
          f"ocen udanych {stats.get('valid_evaluations', 0)}/{stats.get('total_evaluated', 0)}   "
          f"sprzecznosci {stats.get('factual_conflicts', {}).get('count', 0)}")
    if n_failed:
        print(f"[UWAGA]    {n_failed} ocen nieudanych — sprawdz [BLAD] powyzej")
    print(f"JSON       {out_json}\n")
    return out_json


def build_plan(args) -> List[Dict[str, str]]:
    plan = []
    for model_key in args.tested_models:
        for domain in args.domain:
            input_file = TEST_FILES[(model_key, domain)]
            output_dir = os.path.join(args.output_dir, model_key)

            if not input_file:
                print(f"BRAK       {model_key:<8} {domain:<10} sciezka nieuzupelniona w TEST_FILES")
                continue
            if not os.path.isfile(input_file):
                print(f"BRAK       {model_key:<8} {domain:<10} plik nie istnieje: {input_file}")
                continue

            out_json = output_path(input_file, output_dir, args.model, args.suffix)
            if os.path.exists(out_json) and not args.force:
                print(f"POMINIETY  {model_key:<8} {domain:<10} raport istnieje; --force nadpisze")
                continue

            print(f"DO OCENY   {model_key:<8} {domain:<10} {os.path.basename(input_file)}")
            plan.append({"model": model_key, "domain": domain,
                         "input": input_file, "output_dir": output_dir})
    return plan


def main():
    parser = argparse.ArgumentParser(
        description="LLM as a Judge: Ewaluacja jakości odpowiedzi (Skala 1-5) przy użyciu OpenAI",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("-t", "--tested-models", nargs="+", choices=MODELS, default=MODELS,
                        help="Które modele ocenić (domyślnie wszystkie trzy)")
    parser.add_argument("-d", "--domain", nargs="+", choices=DOMAINS, default=DOMAINS,
                        help="Które domeny ocenić (domyślnie wszystkie trzy)")
    parser.add_argument("-i", "--input", default=None,
                        help="Pojedynczy plik JSON z wynikami testu RAG, z pominięciem listy TEST_FILES")
    parser.add_argument("-o", "--output-dir", default=DEFAULT_OUTPUT_DIR, help="Katalog docelowy raportów")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model OpenAI do oceniania")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"), help="Klucz API (domyślnie z .env)")
    parser.add_argument("--delay", type=float, default=1.0, help="Odstęp między zapytaniami w sekundach")
    parser.add_argument("-l", "--limit", type=int, default=DEFAULT_LIMIT, help="Maksymalna liczba pytań")
    parser.add_argument("--suffix", default=None,
                        help="Dopisek do nazwy raportu, żeby dwa warianty nie nadpisały się nawzajem")
    parser.add_argument("--force", action="store_true", help="Nadpisz istniejące raporty")
    parser.add_argument("--dry-run", action="store_true", help="Pokaż plan bez wywołań API")
    args = parser.parse_args()

    if args.input:
        plan = [{"model": args.tested_models[0], "domain": "-",
                 "input": args.input, "output_dir": args.output_dir}]
    else:
        plan = build_plan(args)
        if not plan:
            print("\nNic do zrobienia.")
            return
        print(f"\nDo wykonania: {len(plan)} z 9 komorek x {args.limit} pytan "
              f"= ~{len(plan) * args.limit} zapytan do OpenAI.")

    if args.dry_run:
        print("(--dry-run: nic nie uruchamiam)")
        return

    if not args.api_key:
        print("[BLAD] Brak klucza API OpenAI (OPENAI_API_KEY w .env albo --api-key)")
        return

    try:
        client = OpenAI(api_key=args.api_key)
    except Exception as e:
        print(f"[BLAD] Inicjalizacja klienta OpenAI: {e}")
        return

    done = []
    for idx, job in enumerate(plan, 1):
        if len(plan) > 1:
            print("-" * 78)
            print(f"[{idx}/{len(plan)}] {job['model'].upper()} | {job['domain']}")
            print("-" * 78)
        out = evaluate_file(job["input"], job["output_dir"], client, args)
        done.append((job["model"], job["domain"], out))

    if len(done) > 1:
        print("=" * 78)
        for model_key, domain, out in done:
            print(f"{model_key:<8} {domain:<10} {out if out else 'NIEUDANA'}")


if __name__ == "__main__":
    main()
