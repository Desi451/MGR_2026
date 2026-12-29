import json
import os
import numpy as np
from transformers import AutoTokenizer
import argparse

def format_example(messages, tokenizer):
    messages = [{**msg, "content": msg["content"].strip()} for msg in messages]
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    return prompt + messages[-1]["content"] + tokenizer.eos_token

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=r"d:/MGR_2026/Dastaset_pipeline/4.dataset/output/splits/train/dataset_rynek_with_ctx.jsonl")
    parser.add_argument("--model", type=str, default="speakleash/Bielik-11B-v3.0-Instruct")
    parser.add_argument("--target-length", type=int, default=800,
                         help="Docelowa długość MAX_SEQ_LENGTH do sprawdzenia obcięcia (domyślnie 800)")
    args = parser.parse_args()

    print(f"Ładowanie tokenizera dla modelu: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    lengths = []
    print(f"Analiza pliku: {args.dataset}")

    with open(args.dataset, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)

            full_text = format_example(data["messages"], tokenizer)
            tokens = tokenizer.encode(full_text, add_special_tokens=False)
            lengths.append(len(tokens))

    if not lengths:
        print("Brak danych do analizy.")
        return

    max_len = np.max(lengths)
    min_len = np.min(lengths)
    avg_len = np.mean(lengths)
    p95 = np.percentile(lengths, 95)
    p99 = np.percentile(lengths, 99)

    print("\n=== Wyniki analizy długości tokenów ===")
    print(f"Liczba próbek: {len(lengths)}")
    print(f"Minimalna długość: {min_len} tokenów")
    print(f"Maksymalna długość: {max_len} tokenów")
    print(f"Średnia długość: {avg_len:.2f} tokenów")
    print(f"95. percentyl: {p95:.0f} tokenów")
    print(f"99. percentyl: {p99:.0f} tokenów")
    
    print("\n=== Rekomendacja dla MAX_SEQ_LENGTH ===")
    recommended = 512
    while recommended < max_len:
        recommended *= 2

    print(f"Najdłuższy przykład {max_len} tokenów.")
    print(f"Aby uniknąć ucinania, minimalna długość sekwencji musi wynosić co najmniej {max_len}.")
    print(f"Zalecane ustawienie MAX_SEQ_LENGTH w skrypcie treningowym (najbliższa potęga dwójki): {recommended}")

    lengths_arr = np.array(lengths)
    n_truncated = int(np.sum(lengths_arr > args.target_length))
    pct_truncated = 100 * n_truncated / len(lengths_arr)
    print(f"\n=== Obcięcie przy MAX_SEQ_LENGTH={args.target_length} ===")
    print(f"Próbek przekraczających {args.target_length} tokenów: {n_truncated} / {len(lengths_arr)} ({pct_truncated:.2f}%)")

if __name__ == "__main__":
    main()
