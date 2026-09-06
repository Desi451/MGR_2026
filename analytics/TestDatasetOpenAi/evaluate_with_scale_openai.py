import os
import json
import re
import time
import argparse
from datetime import datetime
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "results")

EVALUATION_SCALE_FILE = os.path.join(SCRIPT_DIR, os.pardir, "evalutaion_scale.md")
DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_LIMIT = 100

JUDGE_TEMPERATURE = 0
JUDGE_SEED = 42

SYSTEM_PROMPT = (
    "Jesteś surowym ekspertem oceniającym jakość odpowiedzi systemu RAG dla wymagań "
    "funkcjonalnych. Odpowiadaj TYLKO w żądanym formacie, bez żadnego wstępu."
)

if not os.path.isfile(EVALUATION_SCALE_FILE):
    raise SystemExit(f"[BLAD] Brak pliku ze skalą ocen: {EVALUATION_SCALE_FILE}")
with open(EVALUATION_SCALE_FILE, "r", encoding="utf-8") as f:
    EVALUATION_SCALE = f.read()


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
    levels = [r["evaluation"]["level"] for r in results if r["evaluation"]["level"] > 0]
    valid = [r for r in results if r["evaluation"]["level"] > 0]
    conflicts = sum(1 for r in valid if r["evaluation"]["has_factual_conflict"])
    useful_known = [r for r in valid if r["evaluation"]["is_useful"] is not None]
    useful = sum(1 for r in useful_known if r["evaluation"]["is_useful"])
    n = len(levels)

    return {
        "total_evaluated": len(results),
        "valid_evaluations": n,
        "failed_evaluations": len(results) - n,
        "average_level": round(sum(levels) / n, 3) if n else 0,
        "factual_conflicts": {
            "count": conflicts,
            "percentage": round(conflicts / n * 100, 2) if n else 0,
        },
        "useful_answers": {
            "count": useful,
            "evaluated": len(useful_known),
            "percentage": round(useful / len(useful_known) * 100, 2) if useful_known else None,
        },
    }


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
    tested_model = metadata.get("model_tested")

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(input_file).replace(".json", "")
    safe_model_name = args.model.replace("/", "_").replace(":", "_")
    out_json = os.path.join(output_dir, f"llm_eval_{base_name}_{safe_model_name}.json")

    start_dt = datetime.now()
    print(f"wejscie    {input_file}")
    print(f"testowany  {tested_model}  |  split={metadata.get('split')}")
    print(f"sedzia     {args.model}  |  pytan: {len(results)}\n")

    evaluations = []
    t0 = time.time()
    suma, n_ok, n_failed = 0, 0, 0

    for i, result in enumerate(results, 1):
        eval_dict = evaluate_answer(
            result.get("raw_question", ""), result.get("expected_answer", ""),
            result.get("generated_answer", ""), result.get("rag_context_hit"),
            result.get("retrieved_context", ""), client, args.model,
        )
        blad = eval_dict.pop("_error", None)

        evaluations.append({
            "question_id": result.get("question_id", i),
            "dataset_index": result.get("dataset_index"),
            "question": result.get("raw_question", ""),
            "rag_context_hit": result.get("rag_context_hit"),
            "retrieved_context": result.get("retrieved_context", ""),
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
            print(f"\n[BLAD] pytanie {i}: {blad}")

        print(f"\r  {i}/{len(results)}   srednia {suma / n_ok if n_ok else 0:.2f}   "
              f"bledow {n_failed}   ", end="", flush=True)

        if i < len(results):
            time.sleep(args.delay)

    print()
    stats = calculate_statistics(evaluations)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "evaluation_metadata": {
                "source_file": input_file,
                "model_tested": tested_model,
                "evaluation_date": start_dt.isoformat(),
                "model_used_for_evaluation": args.model,
                "evaluation_scale_file": os.path.abspath(EVALUATION_SCALE_FILE),
                "judge_temperature": JUDGE_TEMPERATURE,
                "judge_seed": JUDGE_SEED,
            },
            "statistics": stats,
            "evaluations": evaluations,
        }, f, indent=2, ensure_ascii=False)

    uz = stats["useful_answers"]
    print(f"przydatne  {uz['count']}/{uz['evaluated']} odpowiedzi ({uz['percentage']}%)")
    print(f"srednia    {stats['average_level']:.3f}/5   "
          f"ocen udanych {stats['valid_evaluations']}/{stats['total_evaluated']}   "
          f"sprzecznosci {stats['factual_conflicts']['count']}")
    if n_failed:
        print(f"[UWAGA]    {n_failed} ocen nieudanych — sprawdz [BLAD] powyzej")
    print(f"czas       {int(time.time() - t0)}s")
    print(f"JSON       {out_json}\n")
    return out_json


def main():
    parser = argparse.ArgumentParser(description="LLM as a Judge: ocena odpowiedzi RAG w skali 1-5")
    parser.add_argument("-i", "--input", required=True, help="Plik JSON z wynikami testu RAG")
    parser.add_argument("-o", "--output-dir", default=DEFAULT_OUTPUT_DIR, help="Katalog raportów")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model OpenAI do oceniania")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"), help="Klucz API (domyślnie z .env)")
    parser.add_argument("--delay", type=float, default=1.0, help="Odstęp między zapytaniami w sekundach")
    parser.add_argument("-l", "--limit", type=int, default=DEFAULT_LIMIT, help="Maksymalna liczba pytań")
    args = parser.parse_args()

    if not args.api_key:
        print("[BLAD] Brak klucza API OpenAI (OPENAI_API_KEY w .env albo --api-key)")
        return

    evaluate_file(args.input, args.output_dir, OpenAI(api_key=args.api_key), args)


if __name__ == "__main__":
    main()
