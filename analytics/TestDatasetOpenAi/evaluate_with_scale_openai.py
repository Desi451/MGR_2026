import os
import json
import time
import glob
import argparse
from datetime import datetime
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv
from openai import OpenAI

# --- Ładowanie zmiennych środowiskowych z pliku .env ---
load_dotenv()

# --- KONFIGURACJA ---
# Katalog z wynikami testów RAG dla eurollm_new (zgodnie z finetune.py)
EUROLLM_TEST_RESULTS_DIR = "D:/MGR_2026/model_training/eurollm_new/test_results"
DEFAULT_OUTPUT_DIR = "D:/MGR_2026/analytics/evaluation_results"
DEFAULT_MODEL = "gpt-5.4-mini"  # zostawiamy ten model. Samodzielnie bede zmienial w razie potrzeby
DEFAULT_LIMIT = 100
VALID_DOMAINS = ["opieka", "opieka_v2", "rynek", "uokik"]

# Ścieżka do skali ocen (single source of truth)
EVALUATION_SCALE_PATH = "D:/MGR_2026/analytics/evalutaion_scale.md"

def find_latest_test_file(domain: str, test_results_dir: str) -> Optional[str]:
    """
    Auto-wykrywa najnowszy plik JSON wyników testów RAG dla podanej domeny.
    Konwencja nazewnictwa (per finetune.py): test_{domain}_rag_*.json
    """
    pattern = os.path.join(test_results_dir, f"test_{domain}_rag_*.json")
    matches = glob.glob(pattern)
    if not matches:
        return None
    # Sortuj po timestamp w nazwie (YYYYMMDD_HHMMSS) → ostatni = najnowszy
    return sorted(matches)[-1]

def find_absolute_latest_test_file(domain: str, model_dirs: Dict[str, str]) -> Optional[tuple]:
    """
    Przeszukuje wszystkie katalogi wyników i zwraca ścieżkę do bezwzględnie najnowszego pliku testów RAG
    dla podanej domeny wraz z typem modelu (bielik/pllum/eurollm).
    """
    latest_file = None
    latest_model_key = None
    latest_mtime = 0.0

    for model_key, dir_path in model_dirs.items():
        pattern = os.path.join(dir_path, f"test_{domain}_rag_*.json")
        matches = glob.glob(pattern)
        if matches:
            # Znajdź najnowszy plik w tym katalogu na podstawie nazwy (timestampu)
            newest_for_model = sorted(matches)[-1]
            try:
                mtime = os.path.getmtime(newest_for_model)
                if mtime > latest_mtime:
                    latest_mtime = mtime
                    latest_file = newest_for_model
                    latest_model_key = model_key
            except Exception:
                # Fallback: porównanie alfabetyczne nazw plików jeśli getmtime zawiedzie
                if latest_file is None or os.path.basename(newest_for_model) > os.path.basename(latest_file):
                    latest_file = newest_for_model
                    latest_model_key = model_key

    if latest_file and latest_model_key:
        return latest_file, latest_model_key
    return None

def load_test_results(file_path: str) -> Dict:
    """Wczytuje wyniki testów z pliku JSON."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_evaluation_scale_content() -> str:
    """Wczytuje treść skali ocen z pliku markdown."""
    try:
        with open(EVALUATION_SCALE_PATH, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"⚠️ Nie można załadować skali ocen z {EVALUATION_SCALE_PATH}: {e}")
        return "Skala ocen niedostępna. Oceniaj odpowiedzi zgodnie z ogólnymi standardami RAG."

def create_evaluation_prompt(question: str, expected_answer: str, generated_answer: str, rag_context_hit: bool, rag_context: str) -> str:
    """
    Tworzy zoptymalizowany prompt ukierunkowany na realną wartość aplikacyjną konwersacji (UX/Biznes).
    Używa skali ocen wczytanej bezpośrednio z pliku evaluation_scale.md jako jedynego źródła prawdy.
    """
    scale_rules = load_evaluation_scale_content()
    
    prompt = f"""Oceń użyteczność, poprawność merytoryczną i formę językową odpowiedzi wygenerowanej przez model w odniesieniu do pytania użytkownika oraz kontekstu.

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
    return prompt

def parse_evaluation_response(response_text: str) -> Dict[str, Any]:
    """Próbuje wyekstraktować dane z odpowiedzi modelu w formacie klucz-wartość."""
    import re
    
    response_text = response_text.strip()
    result = {
        "level": 0,
        "justification": "",
        "has_factual_conflict": False,
        "key_issues": [],
        "strengths": []
    }
    
    try:
        level_match = re.search(r'LEVEL:\s*\[?(\d+)\]?', response_text, re.IGNORECASE)
        if level_match:
            result["level"] = int(level_match.group(1))
        
        conflict_match = re.search(r'CONFLICT:\s*\[?(tak|nie|yes|no)\]?', response_text, re.IGNORECASE)
        if conflict_match:
            result["has_factual_conflict"] = conflict_match.group(1).lower() in ['tak', 'yes']
        
        justification_match = re.search(r'JUSTIFICATION:\s*\[?(.*?)\]?(?=ISSUES:|STRENGTHS:|$)', response_text, re.IGNORECASE | re.DOTALL)
        if justification_match:
            # Usuwamy ew. zamykający nawias jeśli model zamknął blok na samym końcu tekstu
            result["justification"] = justification_match.group(1).strip().rstrip(']')
        
        issues_match = re.search(r'ISSUES:\s*\[?(.*?)\]?(?=STRENGTHS:|LEVEL:|CONFLICT:|$)', response_text, re.IGNORECASE | re.DOTALL)
        if issues_match:
            issues_text = issues_match.group(1).strip().rstrip(']')
            if issues_text.lower() not in ['brak', 'none', '']:
                result["key_issues"] = [i.strip() for i in issues_text.split(',') if i.strip()]
        
        strengths_match = re.search(r'STRENGTHS:\s*\[?(.*?)\]?(?=LEVEL:|CONFLICT:|JUSTIFICATION:|ISSUES:|$)', response_text, re.IGNORECASE | re.DOTALL)
        if strengths_match:
            strengths_text = strengths_match.group(1).strip().rstrip(']')
            if strengths_text.lower() not in ['brak', 'none', '']:
                result["strengths"] = [s.strip() for s in strengths_text.split(',') if s.strip()]
        
        if result["level"] == 0 and not result["justification"]:
            raise ValueError("Nie udało się wyciągnąć danych - surowy plik: " + response_text)
            
    except Exception as e:
        print(f"⚠️ Nie udało się sparsować odpowiedzi: {str(e)}")
        result["justification"] = f"Błąd parsowania odpowiedzi modelu: {str(e)}"
        result["key_issues"] = ["Nie udało się sparsować odpowiedzi modelu"]
    
    return result

def evaluate_answer(
    question: str, 
    expected_answer: str, 
    generated_answer: str, 
    rag_context_hit: bool, 
    rag_context: str,
    client: OpenAI, 
    model_name: str
) -> Dict[str, Any]:
    """Ocenia pojedynczą odpowiedź przy użyciu API OpenAI."""
    prompt = create_evaluation_prompt(question, expected_answer, generated_answer, rag_context_hit, rag_context)
    
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "Jesteś surowym ekspertem oceniającym metryki odpowiedzi QA dla systemów IT. Odpowiadaj TYLKO w żądanym formacie, bez żadnego wstępu."},
                {"role": "user", "content": prompt}
            ]
        )
        
        response_text = response.choices[0].message.content
        if not response_text:
            print(f"   ❌ BRAK KONTENTU W ODPOWIEDZI: {response}")
            return {"level": 0, "justification": "Brak contentu w message", "has_factual_conflict": False, "key_issues": [], "strengths": []}
            
        evaluation = parse_evaluation_response(response_text)
        return evaluation
        
    except Exception as e:
        print(f"   ❌ BŁĄD OPENAI / API: {str(e)}")
        return {"level": 0, "justification": f"Błąd API: {str(e)}", "has_factual_conflict": False, "key_issues": [f"Błąd: {str(e)}"], "strengths": []}

def calculate_statistics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Oblicza sumaryczne statystyki dla zestawu ocen."""
    total = len(results)
    if total == 0: return {}
    
    level_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 0: 0}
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
            "level_1_poor": {"count": level_counts.get(1, 0), "percentage": round(percentages.get(1, 0), 2)}
        },
        "factual_conflicts": {"count": factual_conflicts, "percentage": round(factual_conflicts / total * 100, 2)},
        "performance_thresholds": {
            "above_4": round((level_counts.get(4, 0) + level_counts.get(5, 0)) / total * 100, 2) if total > 0 else 0,
            "above_3": round((level_counts.get(3, 0) + level_counts.get(4, 0) + level_counts.get(5, 0)) / total * 100, 2) if total > 0 else 0,
            "below_3": round((level_counts.get(1, 0) + level_counts.get(2, 0)) / total * 100, 2) if total > 0 else 0
        }
    }

def main():
    parser = argparse.ArgumentParser(
        description="LLM as a Judge: Ewaluacja jakości odpowiedzi (Skala 1-5) przy użyciu OpenAI",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-t", "--tested-model",
        choices=["bielik", "pllum", "eurollm"],
        default="bielik",
        help="Model, którego wyniki chcemy ewaluować: bielik | pllum | eurollm (domyślnie: bielik)"
    )
    parser.add_argument(
        "-d", "--domain",
        choices=VALID_DOMAINS,
        default="rynek",
        help=(
            "Domena modelu do ewaluacji: opieka | opieka_v2 | rynek | uokik\n"
            "Auto-wykrywa najnowszy plik test_{domain}_rag_*.json z katalogu test_results wybranego modelu.\n"
            "Jeśli podasz --input, ta opcja jest ignorowana."
        )
    )
    parser.add_argument(
        "-i", "--input",
        default=None,
        help="Ścieżka do konkretnego pliku JSON z wynikami testu RAG (nadpisuje --domain)."
    )
    parser.add_argument("-o", "--output-dir", default=DEFAULT_OUTPUT_DIR, help="Katalog docelowy dla raportów")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model OpenAI do oceniania (np. gpt-4o, gpt-4o-mini)")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"), help="Klucz API OpenAI (domyślnie z .env: OPENAI_API_KEY)")
    parser.add_argument("--delay", type=float, default=1.0, help="Opóźnienie w sekundach między zapytaniami (domyślnie 1.0)")
    parser.add_argument("-l", "--limit", type=int, default=DEFAULT_LIMIT, help=f"Maksymalna liczba pytań do oceny (domyślnie {DEFAULT_LIMIT})")
    args = parser.parse_args()

    # Mapowanie typu modelu na katalog z wynikami testów RAG
    model_dirs = {
        "bielik": "D:/MGR_2026/model_training/bielik_new/test_results",
        "pllum": "D:/MGR_2026/model_training/pllum_new/test_results",
        "eurollm": "D:/MGR_2026/model_training/eurollm_new/test_results"
    }

    # --- Wyznaczanie pliku wejściowego ---
    input_file = args.input
    tested_model_type = args.tested_model

    if input_file:
        # Próba automatycznego wykrycia typu modelu na podstawie ścieżki pliku wejściowego
        normalized_path = input_file.replace("\\", "/").lower()
        if "bielik" in normalized_path:
            tested_model_type = "bielik"
        elif "pllum" in normalized_path:
            tested_model_type = "pllum"
        elif "eurollm" in normalized_path:
            tested_model_type = "eurollm"
    else:
        # Priorytet ma katalog modelu wskazanego przez -t, inaczej można podmienić wyniki jednego modelu wynikami drugiego
        test_results_dir = model_dirs[tested_model_type]
        input_file = find_latest_test_file(args.domain, test_results_dir)
        if input_file:
            print(f"🔍 Używam najnowszego pliku dla domeny [{args.domain}] ({tested_model_type}):\n   {input_file}")
        else:
            # Fallback: dopiero gdy wybrany model nie ma testów dla tej domeny, szukamy w pozostałych katalogach
            res = find_absolute_latest_test_file(args.domain, model_dirs)
            if not res:
                print(f"❗️ BŁĄD: Nie znaleziono żadnego pliku test_{args.domain}_rag_*.json w katalogu {test_results_dir}")
                return
            input_file, tested_model_type = res
            print(f"⚠️ Brak testów [{args.domain}] dla modelu [{args.tested_model}] – auto-wykryto plik innego modelu ({tested_model_type}):\n   {input_file}")

    if not args.api_key:
        print("❗️ BŁĄD: Brak klucza API OpenAI. Ustaw zmienną OPENAI_API_KEY w pliku .env lub podaj jako --api-key.")
        return

    try:
        client = OpenAI(api_key=args.api_key)
    except Exception as e:
        print(f"Błąd inicjalizacji klienta OpenAI: {e}")
        return

    print("🚀 Rozpoczynam ewaluację odpowiedzi za pomocą LLM-as-a-Judge (OpenAI)...")
    print(f"📂 Plik wejściowy:  {input_file}")
    print(f"🤖 Model sędziujący: {args.model}\n")

    try:
        test_data = load_test_results(input_file)
    except FileNotFoundError:
        print(f"❗️ BŁĄD: Nie znaleziono pliku {input_file}")
        return

    results = test_data.get('results', [])
    if not results:
        print("⚠️ Brak danych wynikowych w pliku wejściowym!")
        return
        
    if args.limit and args.limit > 0:
        results = results[:args.limit]
        print(f"✂️ Ograniczono analizę do pierwszych {args.limit} pytań.")

    # Wyciągnij metadane modelu z pliku wynikowego (jeśli dostępne)
    metadata = test_data.get('metadata', {})
    tested_model = metadata.get('model_tested', 'eurollm_new')
    print(f"✅ Znaleziono {len(results)} wyników do oceny")
    print(f"   Model testowany: {tested_model}")

    base_name = os.path.basename(input_file).replace('.json', '')
    os.makedirs(args.output_dir, exist_ok=True)
    safe_model_name = args.model.replace("/", "_").replace(":", "_")

    out_json = os.path.join(args.output_dir, f"llm_eval_{base_name}_{safe_model_name}.json")
    out_txt  = os.path.join(args.output_dir, f"llm_eval_{base_name}_{safe_model_name}_report.txt")

    evaluation_results = {
        "evaluation_metadata": {
            "source_file": input_file,
            "model_tested": tested_model,
            "evaluation_date": datetime.now().isoformat(),
            "model_used_for_evaluation": args.model,
            "evaluation_scale": "5-point scale (1-5)",
            "evaluation_platform": "OpenAI",
        },
        "evaluations": [],
        "statistics": {}
    }

    for i, result in enumerate(results, 1):
        question_id = result.get('question_id', i)
        question    = result.get('raw_question', '')
        expected    = result.get('expected_answer', '')
        generated   = result.get('generated_answer', '')
        sim_score   = result.get('similarity_score', 0)
        rag_hit     = result.get('rag_context_hit', False)

        # Pobieramy kontekst RAG - priorytetyzujemy ten 1 chunk, który faktycznie trafił do modelu (Rank 1 hit)
        rag_context = ""
        if result.get('rag_hits') and len(result['rag_hits']) > 0:
            rag_context = result['rag_hits'][0].get('chunk_text', '')
        if not rag_context:
            rag_context = result.get('expected_context', '')

        print(f"\n📝 Ocena {i}/{len(results)} (Question ID: {question_id}) | Similarity: {sim_score:.4f}")

        eval_dict = evaluate_answer(question, expected, generated, rag_hit, rag_context, client, args.model)

        evaluation_results["evaluations"].append({
            "question_id": question_id,
            "original_question": result.get('raw_question', ''),
            "similarity_score": sim_score,
            "rag_context_hit": result.get('rag_context_hit', None),
            "evaluation": eval_dict,
            "timestamp": datetime.now().isoformat()
        })

        level = eval_dict.get('level', 0)
        conflict_icon = "⚠️" if eval_dict.get('has_factual_conflict') else "✅"
        print(f"   {conflict_icon} Poziom: {level}/5 | Konflikt faktograficzny: {eval_dict.get('has_factual_conflict')}")
        if level > 0:
            print(f"   💬 {eval_dict.get('justification', 'Brak uzasadnienia')[:120]}...")

        if i < len(results):
            time.sleep(args.delay)

    print("\n📊 Obliczanie statystyk...")
    stats = calculate_statistics(evaluation_results["evaluations"])
    evaluation_results["statistics"] = stats

    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, indent=2, ensure_ascii=False)

    with open(out_txt, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("RAPORT EWALUACJI LLM-AS-A-JUDGE (OpenAI)\n")
        f.write("=" * 70 + "\n")
        f.write(f"Zestaw testowy:      {input_file}\n")
        f.write(f"Model testowany:     {tested_model}\n")
        f.write(f"Model sędziujący:    {args.model}\n")
        if stats:
            f.write(f"Średnia ocena (1-5): {stats.get('average_level', 0):.3f}\n")
            f.write(f"Sprzeczności faktograficzne: {stats.get('factual_conflicts', {}).get('count', 0)}\n")
            f.write(f"Oceny ≥4 (wysoka jakość):    {stats.get('performance_thresholds', {}).get('above_4', 0)}%\n\n")
        else:
            f.write("Brak pomyślnych odpowiedzi od API — statystyki nie wyliczone.\n\n")

        for eval_entry in evaluation_results["evaluations"]:
            eval_data = eval_entry.get('evaluation', {})
            f.write(f"ID: {eval_entry.get('question_id', '?')} | Sim: {eval_entry.get('similarity_score', 0):.4f} | Ocena: {eval_data.get('level', 0)}/5\n")
            f.write(f"Konflikt faktograficzny: {'❌ SPRZECZNOŚĆ' if eval_data.get('has_factual_conflict') else '✅ OK'}\n")
            f.write(f"Uzasadnienie: {eval_data.get('justification', 'brak')}\n")
            f.write("-" * 40 + "\n")

    print(f"\n✅ Gotowe! Wyniki zapisano w:")
    print(f"   JSON: {out_json}")
    print(f"   TXT:  {out_txt}")

if __name__ == "__main__":
    main()





