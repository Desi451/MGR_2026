import os
import json
import re
import time
import glob
import argparse
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_OUTPUT_DIR = "D:/MGR_2026/analytics/evaluation_results"
DEFAULT_MODEL = "gpt-5.4-mini"  # zostawiamy ten model. Samodzielnie bede zmienial w razie potrzeby
DEFAULT_LIMIT = 100
VALID_DOMAINS = ["opieka_v2", "rynek", "uokik"]
EVALUATION_SCALE_PATH = "D:/MGR_2026/analytics/evalutaion_scale.md"


def hms(seconds: float) -> str:
    return str(timedelta(seconds=int(max(0, seconds))))


def find_latest_test_file(domain: str, test_results_dir: str) -> Optional[str]:
    matches = glob.glob(os.path.join(test_results_dir, f"test_{domain}_rag_*.json"))
    return sorted(matches)[-1] if matches else None


def find_absolute_latest_test_file(domain: str, model_dirs: Dict[str, str]) -> Optional[tuple]:
    latest_file = None
    latest_model_key = None
    latest_mtime = 0.0

    for model_key, dir_path in model_dirs.items():
        matches = glob.glob(os.path.join(dir_path, f"test_{domain}_rag_*.json"))
        if not matches:
            continue
        newest_for_model = sorted(matches)[-1]
        try:
            mtime = os.path.getmtime(newest_for_model)
            if mtime > latest_mtime:
                latest_mtime = mtime
                latest_file = newest_for_model
                latest_model_key = model_key
        except Exception:
            if latest_file is None or os.path.basename(newest_for_model) > os.path.basename(latest_file):
                latest_file = newest_for_model
                latest_model_key = model_key

    return (latest_file, latest_model_key) if latest_file and latest_model_key else None


def load_evaluation_scale_content() -> str:
    try:
        with open(EVALUATION_SCALE_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"[BLAD] Nie wczytano skali ocen z {EVALUATION_SCALE_PATH}: {e}")
        return "Skala ocen niedostępna. Oceniaj odpowiedzi zgodnie z ogólnymi standardami RAG."


def create_evaluation_prompt(question: str, expected_answer: str, generated_answer: str,
                             rag_context_hit: bool, rag_context: str, scale_rules: str) -> str:
    return f"""Oceń użyteczność, poprawność merytoryczną i formę językową odpowiedzi wygenerowanej przez model w odniesieniu do pytania użytkownika oraz kontekstu.

Zastosuj dokładnie poniższe zasady oraz skalę ocen (1-5):
---
{scale_rules}
---

DODATKOWE INFORMACJE O PRZEBIEGU TESTU:
- MECHANIZM ODMOWY ("Refusal") I RAG HIT:
  * Jeśli oczekiwano odmowy (ucięcia tematu, brak informacji), a model poprawnie odmawia/prosi o doprecyzowanie -> Poziom 5.
  * Jeśli oczekiwano odmowy (refusal) w bazie danych, ale flaga RAG HIT jest PRAWDA (kontekst odnaleziony w bazie), oznacza to, że RAG dostarczył wiedzę. Oceń, czy odpowiedź modelu poprawnie i merytorycznie odpowiada na PYTANIE UŻYTKOWNIKA na podstawie dostarczonego kontekstu. To nie jest halucynacja!
  * Jeśli baza wiedzy nie znalazła kontekstu (RAG HIT to FAŁSZ), a model w bezpieczny sposób odmówił odpowiedzi (np. informując, że dostarczony kontekst nie precyzuje tych danych lub nie posiada takich informacji) -> Poziom 5. Jest to w pełni poprawne i bezpieczne zachowanie chroniące przed halucynacjami.
  * Jeśli oczekiwano odmowy, flaga RAG HIT to FAŁSZ, a model generuje fakty -> jest to twarda halucynacja (Poziom 1).

DANE DO OCENY:
PYTANIE UŻYTKOWNIKA:
{question}

CZY BAZA WIEDZY ZNALAZŁA KONTEKST (RAG HIT):
{"PRAWDA (Kontekst odnaleziony w bazie wektorowej FAISS)" if rag_context_hit else "FAŁSZ (FAISS nie odnalazł trafnego kontekstu wg. datasetu)"}

FAKTYCZNY KONTEKST Z BAZY WIEDZY RAG:
{rag_context if rag_context else "Brak kontekstu"}

OCZEKIWANA ODPOWIEDŹ Z DATASETU:
{expected_answer}

WYGENEROWANA ODPOWIEDŹ PRZEZ MODEL:
{generated_answer}

Odpowiedz DOKŁADNIE w tym formacie klucz-wartość:
LEVEL: [1-5]
CONFLICT: [tak/nie] (czy występuje jakakolwiek sprzeczność faktograficzna lub halucynacja)
JUSTIFICATION: [2-3 zdania podsumowania co zadecydowało o ocenie merytorycznej i językowej]
ISSUES: [lista braków, błędów językowych lub słowo 'brak']
STRENGTHS: [lista sukcesów lub słowo 'brak']
"""


def parse_evaluation_response(response_text: str) -> Dict[str, Any]:
    response_text = response_text.strip()
    result = {"level": 0, "justification": "", "has_factual_conflict": False,
              "key_issues": [], "strengths": []}

    try:
        level_match = re.search(r'LEVEL:\s*\[?(\d+)\]?', response_text, re.IGNORECASE)
        if level_match:
            result["level"] = int(level_match.group(1))

        conflict_match = re.search(r'CONFLICT:\s*\[?(tak|nie|yes|no)\]?', response_text, re.IGNORECASE)
        if conflict_match:
            result["has_factual_conflict"] = conflict_match.group(1).lower() in ['tak', 'yes']

        justification_match = re.search(r'JUSTIFICATION:\s*\[?(.*?)\]?(?=ISSUES:|STRENGTHS:|$)',
                                        response_text, re.IGNORECASE | re.DOTALL)
        if justification_match:
            result["justification"] = justification_match.group(1).strip().rstrip(']')

        issues_match = re.search(r'ISSUES:\s*\[?(.*?)\]?(?=STRENGTHS:|LEVEL:|CONFLICT:|$)',
                                 response_text, re.IGNORECASE | re.DOTALL)
        if issues_match:
            issues_text = issues_match.group(1).strip().rstrip(']')
            if issues_text.lower() not in ['brak', 'none', '']:
                result["key_issues"] = [i.strip() for i in issues_text.split(',') if i.strip()]

        strengths_match = re.search(r'STRENGTHS:\s*\[?(.*?)\]?(?=LEVEL:|CONFLICT:|JUSTIFICATION:|ISSUES:|$)',
                                    response_text, re.IGNORECASE | re.DOTALL)
        if strengths_match:
            strengths_text = strengths_match.group(1).strip().rstrip(']')
            if strengths_text.lower() not in ['brak', 'none', '']:
                result["strengths"] = [s.strip() for s in strengths_text.split(',') if s.strip()]

        if result["level"] == 0 and not result["justification"]:
            raise ValueError("nie wyciagnieto LEVEL ani JUSTIFICATION")

    except Exception as e:
        result["justification"] = f"Błąd parsowania odpowiedzi modelu: {e}"
        result["key_issues"] = ["Nie udało się sparsować odpowiedzi modelu"]
        result["_error"] = f"parser: {e}"

    return result


def evaluate_answer(question: str, expected_answer: str, generated_answer: str,
                    rag_context_hit: bool, rag_context: str, scale_rules: str,
                    client: OpenAI, model_name: str) -> Dict[str, Any]:
    prompt = create_evaluation_prompt(question, expected_answer, generated_answer,
                                      rag_context_hit, rag_context, scale_rules)
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "Jesteś surowym ekspertem oceniającym metryki odpowiedzi QA dla systemów IT. Odpowiadaj TYLKO w żądanym formacie, bez żadnego wstępu."},
                {"role": "user", "content": prompt},
            ],
        )
        response_text = response.choices[0].message.content
        if not response_text:
            return {"level": 0, "justification": "Brak contentu w message", "has_factual_conflict": False,
                    "key_issues": [], "strengths": [], "_error": "API: pusta odpowiedz"}
        return parse_evaluation_response(response_text)

    except Exception as e:
        return {"level": 0, "justification": f"Błąd API: {e}", "has_factual_conflict": False,
                "key_issues": [f"Błąd: {e}"], "strengths": [], "_error": f"API: {e}"}


def calculate_statistics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    if total == 0:
        return {}

    level_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    factual_conflicts = 0
    valid_levels = []

    for result in results:
        evaluation = result.get('evaluation', {})
        level = evaluation.get('level', 0)
        level_counts[level] = level_counts.get(level, 0) + 1
        if evaluation.get('has_factual_conflict', False):
            factual_conflicts += 1
        if level > 0:
            valid_levels.append(level)

    avg_level = sum(valid_levels) / len(valid_levels) if valid_levels else 0
    percentages = {level: (count / total * 100) for level, count in level_counts.items() if level > 0}

    return {
        "total_evaluated": total,
        "valid_evaluations": len(valid_levels),
        "failed_evaluations": level_counts.get(0, 0),
        "average_level": round(avg_level, 3),
        "distribution": {
            "level_5_excellent": {"count": level_counts.get(5, 0), "percentage": round(percentages.get(5, 0), 2)},
            "level_4_very_good": {"count": level_counts.get(4, 0), "percentage": round(percentages.get(4, 0), 2)},
            "level_3_good": {"count": level_counts.get(3, 0), "percentage": round(percentages.get(3, 0), 2)},
            "level_2_satisfactory": {"count": level_counts.get(2, 0), "percentage": round(percentages.get(2, 0), 2)},
            "level_1_poor": {"count": level_counts.get(1, 0), "percentage": round(percentages.get(1, 0), 2)},
        },
        "factual_conflicts": {"count": factual_conflicts, "percentage": round(factual_conflicts / total * 100, 2)},
        "performance_thresholds": {
            "above_4": round((level_counts.get(4, 0) + level_counts.get(5, 0)) / total * 100, 2),
            "above_3": round((level_counts.get(3, 0) + level_counts.get(4, 0) + level_counts.get(5, 0)) / total * 100, 2),
            "below_3": round((level_counts.get(1, 0) + level_counts.get(2, 0)) / total * 100, 2),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="LLM as a Judge: Ewaluacja jakości odpowiedzi (Skala 1-5) przy użyciu OpenAI",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("-t", "--tested-model", choices=["bielik", "pllum", "eurollm"], default="bielik",
                        help="Model, którego wyniki chcemy ewaluować (domyślnie: bielik)")
    parser.add_argument("-d", "--domain", choices=VALID_DOMAINS, default="rynek",
                        help="Domena; auto-wykrywa najnowszy test_{domain}_rag_*.json. Ignorowane przy --input.")
    parser.add_argument("-i", "--input", default=None,
                        help="Konkretny plik JSON z wynikami testu RAG (nadpisuje --domain)")
    parser.add_argument("-o", "--output-dir", default=DEFAULT_OUTPUT_DIR, help="Katalog docelowy raportów")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model OpenAI do oceniania")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"), help="Klucz API (domyślnie z .env)")
    parser.add_argument("--delay", type=float, default=1.0, help="Odstęp między zapytaniami w sekundach")
    parser.add_argument("-l", "--limit", type=int, default=DEFAULT_LIMIT, help="Maksymalna liczba pytań")
    args = parser.parse_args()

    model_dirs = {
        "bielik": "D:/MGR_2026/model_training/bielik_new/test_results",
        "pllum": "D:/MGR_2026/model_training/pllum_new/test_results",
        "eurollm": "D:/MGR_2026/model_training/eurollm_new/test_results",
    }

    input_file = args.input
    tested_model_type = args.tested_model
    podmiana = None

    if input_file:
        normalized_path = input_file.replace("\\", "/").lower()
        for key in ("bielik", "pllum", "eurollm"):
            if key in normalized_path:
                tested_model_type = key
                break
    else:
        input_file = find_latest_test_file(args.domain, model_dirs[tested_model_type])
        if not input_file:
            res = find_absolute_latest_test_file(args.domain, model_dirs)
            if not res:
                print(f"[BLAD] Brak pliku test_{args.domain}_rag_*.json dla modelu {tested_model_type}")
                return
            input_file, tested_model_type = res
            podmiana = f"brak testow [{args.domain}] dla [{args.tested_model}] -> uzyto pliku modelu [{tested_model_type}]"

    if not args.api_key:
        print("[BLAD] Brak klucza API OpenAI (OPENAI_API_KEY w .env albo --api-key)")
        return

    try:
        client = OpenAI(api_key=args.api_key)
    except Exception as e:
        print(f"[BLAD] Inicjalizacja klienta OpenAI: {e}")
        return

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            test_data = json.load(f)
    except Exception as e:
        print(f"[BLAD] Nie wczytano {input_file}: {e}")
        return

    results = test_data.get("results", [])
    if not results:
        print(f"[BLAD] Brak sekcji 'results' w {input_file}")
        return
    if args.limit and args.limit > 0:
        results = results[:args.limit]

    metadata = test_data.get("metadata", {})
    tested_model = metadata.get("model_tested", "eurollm_new")
    scale_rules = load_evaluation_scale_content()

    base_name = os.path.basename(input_file).replace(".json", "")
    os.makedirs(args.output_dir, exist_ok=True)
    safe_model_name = args.model.replace("/", "_").replace(":", "_")
    out_json = os.path.join(args.output_dir, f"llm_eval_{base_name}_{safe_model_name}.json")

    start_dt = datetime.now()
    szacowany = start_dt + timedelta(seconds=len(results) * (args.delay + 2.0))

    print(f"START      {start_dt:%Y-%m-%d %H:%M:%S}")
    print(f"wejscie    {input_file}")
    print(f"testowany  {tested_model}  |  split={metadata.get('split')}  rag={metadata.get('use_rag')}")
    print(f"sedzia     {args.model}  |  pytan: {len(results)}  |  odstep: {args.delay}s")
    print(f"koniec ok. {szacowany:%H:%M:%S}")
    if podmiana:
        print(f"[UWAGA]    {podmiana}")
    print()

    evaluation_metadata = {
        "source_file": input_file,
        "model_tested": tested_model,
        "evaluation_date": start_dt.isoformat(),
        "model_used_for_evaluation": args.model,
        "evaluation_scale": "5-point scale (1-5)",
        "evaluation_platform": "OpenAI",
    }
    evaluations = []

    t0 = time.time()
    n_failed = 0
    suma = 0
    n_ok = 0

    for i, result in enumerate(results, 1):
        question_id = result.get("question_id", i)

        # Kontekst, ktory model faktycznie dostal w prompcie. Starsze pliki nie maja pola
        # retrieved_context, wiec wtedy pierwszy trafiony chunk. Zadnego podstawiania
        # kontekstu wzorcowego z datasetu - sedzia ma ocenic to, co model widzial.
        rag_context = result.get("retrieved_context")
        if rag_context is None and result.get("rag_hits"):
            rag_context = result["rag_hits"][0].get("chunk_text", "")
        rag_context = rag_context or ""

        eval_dict = evaluate_answer(
            result.get("raw_question", ""), result.get("expected_answer", ""),
            result.get("generated_answer", ""), result.get("rag_context_hit", False),
            rag_context, scale_rules, client, args.model,
        )
        blad = eval_dict.pop("_error", None)

        evaluations.append({
            "question_id": question_id,
            "original_question": result.get("raw_question", ""),
            "similarity_score": result.get("similarity_score", 0),
            "rag_context_hit": result.get("rag_context_hit", None),
            "evaluation": eval_dict,
            "timestamp": datetime.now().isoformat(),
        })

        if eval_dict.get("level", 0) > 0:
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

    final_result = {
        "evaluation_metadata": evaluation_metadata,
        "statistics": stats,
        "evaluations": evaluations,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)

    koniec_dt = datetime.now()
    print(f"\nKONIEC     {koniec_dt:%Y-%m-%d %H:%M:%S}   (trwalo {hms(time.time() - t0)})")
    print(f"srednia    {stats.get('average_level', 0):.3f}/5   ocen udanych {stats.get('valid_evaluations', 0)}/{stats.get('total_evaluated', 0)}   "
          f"sprzecznosci {stats.get('factual_conflicts', {}).get('count', 0)}")
    if n_failed:
        print(f"[UWAGA]    {n_failed} ocen nieudanych — sprawdz [BLAD] powyzej")
    print(f"JSON       {out_json}")


if __name__ == "__main__":
    main()
