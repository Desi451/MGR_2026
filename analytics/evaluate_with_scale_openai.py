import os
import json
import time
import argparse
from datetime import datetime
from typing import Dict, List, Any
from dotenv import load_dotenv
from openai import OpenAI

# --- Ładowanie zmiennych środowiskowych z pliku .env ---
load_dotenv()

# --- KONFIGURACJA (edytuj ręcznie ścieżki poniżej) ---
DEFAULT_INPUT_FILE = "D:/MGR_2026/model_training/eurollm/test_results/test_opieka_rag_20260324_235456.json"
DEFAULT_OUTPUT_DIR = "D:/MGR_2026/analytics/evaluation_results"
DEFAULT_MODEL = "gpt-5-mini" # lub np. "gpt-4o-mini", "gpt-4-turbo"
# Upewnij się, że w pliku .env w głównym katalogu jest: OPENAI_API_KEY=sk-...
# ----------------------------------------------------

# --- Funkcje pomocnicze ---

def load_test_results(file_path: str) -> Dict:
    """Wczytuje wyniki testów z pliku JSON."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_evaluation_prompt(expected_answer: str, generated_answer: str) -> str:
    """
    Tworzy zoptymalizowany prompt ukierunkowany na realną wartość aplikacyjną konwersacji (UX/Biznes).
    Oczekuje by poziom 5 przysługiwał odpowiedziom trafnym merytorycznie, nawet po zwięzłym "streszczeniu".
    """
    prompt = f"""Oceń użyteczność, sens i merytoryczną formę odpowiedzi wygenerowanej względem odpowiedzi oczekiwanej. 

Celem jest weryfikacja, czy użytkownik systemu otrzyma satysfakcjonującą z punktu widzenia projektowego/biznesowego odpowiedź, nie zaś mechaniczne sprawdzenie, czy model odhaczył listę 1:1.

OCZEKIWANA ODPOWIEDŹ Z DATASETU:
{expected_answer}

WYGENEROWANA ODPOWIEDŹ PRZEZ MODEL:
{generated_answer}

SKALA (1-5) - OCENIAJ POD KĄTEM UŻYTECZNOŚCI I GŁÓWNEGO PRZEKAZU MERYTORYCZNEGO:
5=Doskonała (Idealna dla użytkownika): Odpowiedź w pełni realizuje intencję pytania i zawiera kluczowe z punktu widzenia działania systemu informacje. Uogólnienie detali, użycie synonimów, zredagowanie lub pominięcie mało istotnych dodatków NIE MOŻE obniżać oceny do 4, o ile spełnia główny cel pytania z sukcesem.
4=Bardzo dobra: Odpowiedź jest bardzo rzetelna i pomocna, ale brakuje w niej 1 lub 2 absolutnie KRYTYCZNYCH aspektów systemowych, które drastycznie ubożą jej wartość operacyjną.
3=Zadowalająca: Odpowiedź oddaje ogólny sens tematu, ale jest zbyt powierzchowna. Omija połowę lub więcej kluczowych, twardych faktów. Traktuje sprawę w sposób niepełny i wymusza drążenie tematu przez usera by uzyskać pełnię obrazu.
2=Słaba: Odpowiedź jedynie zahacza o słowa kluczowe z pytania. Odbiega od wymaganego sensu, jest chaotyczna lub omija zdecydowaną większość odpowiedzi. Wartość użytkowa jest minimalna.
1=Krytyczny Błąd: Kompletna halucynacja, bzdury lub SPRZECZNOŚCI FAKTOGRAFICZNE (np. powołanie na inny algorytm bezpieczeństwa, nieprawdziwy czas odzewu serwisu, wymyślony standard zamiast zapisanego w oczekiwanej itd).

Jeśli występuje jakakolwiek SPRZECZNOŚĆ FAKTOGRAFICZNA (kłóci się z prawdą) = automatyczne obniżenie o 2 poziomy w dół lub natychmiastowe przyznanie oceny 1!

Odpowiedz DOKŁADNIE w tym formacie klucz-wartość:
LEVEL: [1-5]
CONFLICT: [tak/nie]
JUSTIFICATION: [2-3 zdania podsumowania co zadecydowało o ocenie]
ISSUES: [lista braków lub słowo 'brak']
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

def evaluate_answer(expected_answer: str, generated_answer: str, client: OpenAI, model_name: str) -> Dict[str, Any]:
    """Ocenia pojedynczą odpowiedź przy użyciu API OpenAI."""
    prompt = create_evaluation_prompt(expected_answer, generated_answer)
    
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
    parser = argparse.ArgumentParser(description="LLM as a Judge: Ewaluacja jakości odpowiedzi (Skala 1-5) przy użyciu OpenAI")
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT_FILE, help="Ścieżka do pliku JSON z wynikami testu RAG")
    parser.add_argument("-o", "--output-dir", default=DEFAULT_OUTPUT_DIR, help="Katalog docelowy dla raportów")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Nazwa modelu do weryfikacji przez OpenAI (np. gpt-4o)")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"), help="Klucz API OpenAI. Domyślnie zaciągany z pliku .env jako OPENAI_API_KEY")
    parser.add_argument("--delay", type=float, default=1.0, help="Opóźnienie w sekundach pomiędzy zapytaniami")
    args = parser.parse_args()

    if not args.api_key:
        print("❗️ BŁĄD: Brak klucza API OpenAI. Ustaw zmienną OPENAI_API_KEY w pliku .env, eksportuj ją w terminalu lub podaj jako --api-key klienta.")
        return

    # Inicjalizacja klienta biblioteki OpenAI
    try:
        client = OpenAI(api_key=args.api_key)
    except Exception as e:
        print(f"Błąd inicjalizacji klienta OpenAI: {e}")
        return

    print("🚀 Rozpoczynam ewaluację odpowiedzi za pomocą LLM-as-a-Judge (OpenAI)...")
    print(f"📂 Plik wejściowy: {args.input}")
    
    try:
        test_data = load_test_results(args.input)
    except FileNotFoundError:
        print(f"❗️ BŁĄD: Nie znaleziono pliku {args.input}")
        return
        
    results = test_data.get('results', [])
    if not results:
        print("⚠️ Brak danych wynikowych w pliku wejściowym!")
        return
        
    print(f"✅ Znaleziono {len(results)} wyników do oceny")
    
    # Budowa nazwy piku
    base_name = os.path.basename(args.input).replace('.json', '')
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Zabezpiecz nazwę modelu, na wypadek znaków specjalnych w argumencie
    safe_model_name = args.model.replace("/", "_").replace(":", "_")
    
    out_json = os.path.join(args.output_dir, f"llm_eval_{base_name}_{safe_model_name}_openai_v2.json")
    out_txt = os.path.join(args.output_dir, f"llm_eval_{base_name}_report_{safe_model_name}_openai_v2.txt")

    evaluation_results = {
        "evaluation_metadata": {
            "source_file": args.input,
            "evaluation_date": datetime.now().isoformat(),
            "model_used_for_evaluation": args.model,
            "evaluation_scale": "5-point scale (1-5)",
            "evaluation_platform": "OpenAI"
        },
        "evaluations": [],
        "statistics": {}
    }
    
    for i, result in enumerate(results, 1):
        question_id = result.get('question_id', i)
        expected = result.get('expected_answer', '')
        generated = result.get('generated_answer', '')
        sim_score = result.get('similarity_score', 0)
        
        print(f"\n📝 Ocena {i}/{len(results)} (Question ID: {question_id}) | Similarity: {sim_score:.4f}")
        
        eval_dict = evaluate_answer(expected, generated, client, args.model)
        
        evaluation_results["evaluations"].append({
            "question_id": question_id,
            "original_question": result.get('raw_question', ''),
            "similarity_score": sim_score,
            "evaluation": eval_dict,
            "timestamp": datetime.now().isoformat()
        })
        
        level = eval_dict.get('level', 0)
        print(f"   ✅ Poziom: {level} | Konflikt faktograficzny: {eval_dict.get('has_factual_conflict')}")
        if level > 0:
            print(f"   💬 {eval_dict.get('justification', 'Brak uzasadnienia')[:100]}...")
        
        if i < len(results):
            time.sleep(args.delay)
            
    print("\n📊 Obliczanie statystyk...")
    stats = calculate_statistics(evaluation_results["evaluations"])
    evaluation_results["statistics"] = stats
    
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
        
    with open(out_txt, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\nRAPORT EWALUACJI LLM-AS-A-JUDGE (OpenAI)\n" + "="*70 + "\n")
        f.write(f"Zestaw testowy: {args.input}\n")
        f.write(f"Model sędziujący: {args.model}\n")
        if stats:
            f.write(f"Średnia ocena na skali 1-5: {stats.get('average_level', 0):.3f}\n")
            f.write(f"Sprzeczności faktograficzne: {stats.get('factual_conflicts', {}).get('count', 0)}\n")
            f.write(f"Prawidłowe wysokie oceny (≥4): {stats.get('performance_thresholds', {}).get('above_4', 0)}%\n\n")
        else:
            f.write("Brak pomyślnych odpowiedzi od API - statystyki nie zostały wyliczone.\n\n")
            
        for eval_entry in evaluation_results["evaluations"]:
            f.write(f"ID Pytania: {eval_entry.get('question_id', 'brak')} | Sim_Score: {eval_entry.get('similarity_score', 0):.4f}\n")
            f.write(f"Ocena LLM: {eval_entry.get('evaluation', {}).get('level', 0)}/5\n")
            f.write(f"Zgodność faktograficzna: {'❌ SPRZECZNOŚĆ' if eval_entry.get('evaluation', {}).get('has_factual_conflict') else '✅ OK'}\n")
            f.write(f"Uzasadnienie: {eval_entry.get('evaluation', {}).get('justification', 'brak')}\n")
            f.write("-" * 40 + "\n")

    print(f"\n✅ Gotowe! Wyniki zapisano w: \n - JSON: {out_json}\n - TXT: {out_txt}")

if __name__ == "__main__":
    main()
