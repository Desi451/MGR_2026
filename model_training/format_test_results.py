import os
import json
from pathlib import Path

def format_json_results(json_path: Path):
    base_dir = Path(__file__).parent
    model_dir_name = json_path.parent.parent.name
    output_dir = base_dir / "formatted_results" / model_dir_name
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Przetwarzanie: {json_path.relative_to(base_dir)} -> {output_dir.relative_to(base_dir)}")
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"  [BŁĄD] Nie można odczytać pliku {json_path}: {e}")
        return

    # Sprawdzenie struktury
    if "metadata" not in data or "results" not in data:
        print("  [POMINIĘTO] Plik nie posiada wymaganej struktury (metadata i results).")
        return

    metadata = data["metadata"]
    results = data["results"]

    # 1. Tworzenie uproszczonej wersji JSON z dołączonym oczekiwanym kontekstem
    simple_results = []
    for r in results:
        exp_ctx = r.get("expected_context")
        if isinstance(exp_ctx, str):
            exp_ctx = exp_ctx.split("\n")
            
        simple_res = {
            "question_id": r.get("question_id"),
            "raw_question": r.get("raw_question"),
            "expected_context": exp_ctx,
            "rag_context_hit": r.get("rag_context_hit"),
            "rag_best_match_rank": r.get("rag_best_match_rank"),
            "rag_match_type": r.get("rag_match_type"),
            "expected_answer": r.get("expected_answer"),
            "generated_answer": r.get("generated_answer"),
            "similarity_score": r.get("similarity_score")
        }
        simple_results.append(simple_res)

    simple_data = {
        "metadata": metadata,
        "results": simple_results
    }

    simple_json_path = output_dir / f"{json_path.stem}_simple.json"
    try:
        with open(simple_json_path, 'w', encoding='utf-8') as f:
            json.dump(simple_data, f, ensure_ascii=False, indent=4)
        print(f"  [OK] Zapisano uproszczony JSON: {simple_json_path.name}")
    except Exception as e:
        print(f"  [BŁĄD] Nie można zapisać uproszczonego JSON: {e}")

def main():
    base_dir = Path(__file__).parent
    formatted_dir = base_dir / "formatted_results"
    print(f"Rozpoczęcie formatowania wyników testów w: {base_dir.resolve()}")
    
    # Usuwanie starych plików Markdown z katalogu formatted_results
    if formatted_dir.exists():
        for md_path in formatted_dir.rglob("*.md"):
            try:
                print(f"Usuwanie starego pliku Markdown: {md_path.relative_to(base_dir)}")
                md_path.unlink()
            except Exception as e:
                print(f"  [BŁĄD] Nie można usunąć {md_path}: {e}")
                
    # Szukamy katalogów test_results w model_training
    count = 0
    for path in base_dir.rglob("*.json"):
        # Ignorujemy już wygenerowane proste wersje
        if path.name.endswith("_simple.json"):
            continue
        # Ignorujemy pliki wewnątrz folderu formatted_results
        if "formatted_results" in path.parts:
            continue
        # Sprawdzamy czy plik znajduje się w podkatalogu test_results
        if "test_results" in path.parts:
            format_json_results(path)
            count += 1
            
    print(f"\nZakończono! Przetworzono {count} plików JSON.")

if __name__ == "__main__":
    main()
