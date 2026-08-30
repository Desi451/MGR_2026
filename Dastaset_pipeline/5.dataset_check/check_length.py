import json
import os
import numpy as np
from transformers import AutoTokenizer
import argparse

def format_chatml(messages, tokenizer):
    system_content = ""
    user_content = ""
    response_content = ""

    for msg in messages:
        if msg["role"] == "system":
            system_content = msg["content"]
        elif msg["role"] == "user":
            user_content = msg["content"]
        elif msg["role"] == "assistant":
            response_content = msg["content"]

    full_text = ""
    if system_content:
        full_text += f"<|im_start|>system\n{system_content}<|im_end|>\n"

    full_text += f"<|im_start|>user\n{user_content}<|im_end|>\n"
    full_text += f"<|im_start|>assistant\n{response_content}"

    if tokenizer.eos_token:
        full_text += tokenizer.eos_token

    return full_text

def format_llama3(messages, tokenizer):
    """Format Llama-3 (special tokens) używany przez PLLuM — zgodny z pllum_new/finetune.py::format_instruction
    i rag_common.py::build_prompt(style="llama3"). ChatML (<|im_start|>/<|im_end|>) NIE jest formatem treningowym PLLuM."""
    system_content = ""
    user_content = ""
    response_content = ""

    for msg in messages:
        if msg["role"] == "system":
            system_content = msg["content"]
        elif msg["role"] == "user":
            user_content = msg["content"]
        elif msg["role"] == "assistant":
            response_content = msg["content"]

    full_text = "<|begin_of_text|>"
    if system_content:
        full_text += f"<|start_header_id|>system<|end_header_id|>\n\n{system_content}<|eot_id|>\n"

    full_text += f"<|start_header_id|>user<|end_header_id|>\n\n{user_content}<|eot_id|>\n"
    full_text += f"<|start_header_id|>assistant<|end_header_id|>\n\n{response_content}"

    if tokenizer.eos_token:
        full_text += tokenizer.eos_token

    return full_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=r"d:/MGR_2026/Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_rynek_with_ctx.jsonl")
    parser.add_argument("--model", type=str, default="speakleash/Bielik-11B-v3.0-Instruct")
    parser.add_argument("--prompt-style", type=str, choices=["auto", "chatml", "llama3"], default="auto",
                         help="Format promptu do liczenia tokenów: 'chatml' (Bielik/EuroLLM), 'llama3' (PLLuM), "
                              "'auto' wykrywa PLLuM po nazwie modelu (domyślnie)")
    parser.add_argument("--target-length", type=int, default=800,
                         help="Docelowa długość MAX_SEQ_LENGTH do sprawdzenia obcięcia (domyślnie 800)")
    args = parser.parse_args()

    if args.prompt_style == "auto":
        prompt_style = "llama3" if "pllum" in args.model.lower() else "chatml"
    else:
        prompt_style = args.prompt_style
    format_fn = format_llama3 if prompt_style == "llama3" else format_chatml

    print(f"Ładowanie tokenizera dla modelu: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"Format promptu: {prompt_style}")

    lengths = []
    print(f"Analiza pliku: {args.dataset}")

    with open(args.dataset, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)

            full_text = format_fn(data.get("messages", []), tokenizer)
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
    for p in [512, 1024, 2048, 4096, 8192]:
        if max_len <= p:
            recommended = p
            break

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
