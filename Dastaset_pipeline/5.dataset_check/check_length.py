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
                         help="Target MAX_SEQ_LENGTH to check truncation against (default 800)")
    args = parser.parse_args()

    print(f"Loading tokenizer for model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    lengths = []
    print(f"Analyzing file: {args.dataset}")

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
        print("No data to analyze.")
        return

    max_len = np.max(lengths)
    min_len = np.min(lengths)
    avg_len = np.mean(lengths)
    p95 = np.percentile(lengths, 95)
    p99 = np.percentile(lengths, 99)

    print("\n=== Token length analysis ===")
    print(f"Number of samples: {len(lengths)}")
    print(f"Minimum length: {min_len} tokens")
    print(f"Maximum length: {max_len} tokens")
    print(f"Average length: {avg_len:.2f} tokens")
    print(f"95th percentile: {p95:.0f} tokens")
    print(f"99th percentile: {p99:.0f} tokens")
    
    print("\n=== Recommendation for MAX_SEQ_LENGTH ===")
    recommended = 512
    while recommended < max_len:
        recommended *= 2

    print(f"Longest example: {max_len} tokens.")
    print(f"To avoid truncation, the sequence length must be at least {max_len}.")
    print(f"Recommended MAX_SEQ_LENGTH in the training script (next power of two): {recommended}")

    lengths_arr = np.array(lengths)
    n_truncated = int(np.sum(lengths_arr > args.target_length))
    pct_truncated = 100 * n_truncated / len(lengths_arr)
    print(f"\n=== Truncation at MAX_SEQ_LENGTH={args.target_length} ===")
    print(f"Samples exceeding {args.target_length} tokens: {n_truncated} / {len(lengths_arr)} ({pct_truncated:.2f}%)")

if __name__ == "__main__":
    main()
