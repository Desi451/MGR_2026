import argparse
import glob
import json
import os

import numpy as np


SKIP_ANSWERS = {
    "Dostarczone wymagania funkcjonalne nie precyzują tych informacji.",
    "Dostarczony dokument nie zawiera szczegółów technicznych ani implementacyjnych na ten temat.",
}


def load_assistant_answers(path):
    answers = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            for msg in data.get("messages", []):
                if msg.get("role") == "assistant":
                    content = msg.get("content", "")
                    if content.strip() in SKIP_ANSWERS:
                        skipped += 1
                    else:
                        answers.append(content)
                    break
    return answers, skipped


def compute_stats(values):
    arr = np.array(values)
    return {
        "count": len(arr),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }


def print_stats(title, stats):
    print(f"    {title:<12} min={stats['min']:<6} max={stats['max']:<6} "
          f"srednia={stats['mean']:<8.1f} mediana={stats['median']:<8.1f} p95={stats['p95']:<8.1f}")


def analyze_file(path, tokenizer, n_extremes):
    answers, skipped = load_assistant_answers(path)
    if not answers:
        print(f"\n{os.path.relpath(path)}: brak odpowiedzi asystenta.")
        return

    chars = [len(a) for a in answers]
    words = [len(a.split()) for a in answers]

    skipped_info = f", pominieto {skipped} 'brak danych'" if skipped else ""
    print(f"\n{os.path.relpath(path)}  ({len(answers)} odpowiedzi{skipped_info})")
    print_stats("Znaki", compute_stats(chars))
    print_stats("Slowa", compute_stats(words))

    if tokenizer is not None:
        tokens = [len(tokenizer.encode(a, add_special_tokens=False)) for a in answers]
        print_stats("Tokeny", compute_stats(tokens))
        lengths_for_extremes = tokens
        unit = "tokenow"
    else:
        lengths_for_extremes = words
        unit = "slow"

    if n_extremes > 0:
        order = np.argsort(lengths_for_extremes)
        shortest = order[:n_extremes]
        longest = order[::-1][:n_extremes]

        print(f"    Najkrotsze odpowiedzi ({unit}):")
        for i in shortest:
            print(f"      [{lengths_for_extremes[i]}] {answers[i][:100]!r}")

        print(f"    Najdluzsze odpowiedzi ({unit}):")
        for i in longest:
            print(f"      [{lengths_for_extremes[i]}] {answers[i][:100]!r}")


def main():
    parser = argparse.ArgumentParser(description="Sprawdza dlugosc odpowiedzi asystenta w datasetach JSONL.")
    parser.add_argument("--dir", type=str,
                         default=r"d:/MGR_2026/Dastaset_pipeline/4.dataset/output/jsonl_with_context",
                         help="Katalog przeszukiwany rekurencyjnie w poszukiwaniu plikow *.jsonl")
    parser.add_argument("--model", type=str, default="speakleash/Bielik-11B-v3.0-Instruct",
                         help="Model tokenizera uzywany do liczenia dlugosci w tokenach")
    parser.add_argument("--no-tokenizer", action="store_true",
                         help="Pomija liczenie dlugosci w tokenach (tylko znaki i slowa)")
    parser.add_argument("--extremes", type=int, default=3,
                         help="Liczba najkrotszych/najdluzszych przykladow do wypisania na plik")
    args = parser.parse_args()

    all_files = glob.glob(os.path.join(args.dir, "**", "*.jsonl"), recursive=True)
    files = sorted(f for f in all_files if "with_ctx" in os.path.basename(f))
    if not files:
        print(f"Nie znaleziono plikow *with_ctx*.jsonl w {args.dir}")
        return

    tokenizer = None
    if not args.no_tokenizer:
        from transformers import AutoTokenizer
        print(f"Ladowanie tokenizera: {args.model}")
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print("=" * 70)
    print(f"SPRAWDZANIE DLUGOSCI ODPOWIEDZI ({len(files)} plikow)")
    print("=" * 70)

    for path in files:
        analyze_file(path, tokenizer, args.extremes)


if __name__ == "__main__":
    main()
