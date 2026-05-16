import json

data = [json.loads(l) for l in open("d:/MGR_2026/requirement_pipeline/datasets/jsonl_optimized/dataset_opieka_rag_optimized.jsonl", "r", encoding="utf-8")]

refusals = []
for item in data:
    for m in item["messages"]:
        if m["role"] == "assistant":
            txt = m["content"].lower()
            if "brak" in txt and ("kontekst" in txt or "informacj" in txt):
                refusals.append(item)
            break

print(f"Refusal count: {len(refusals)} / {len(data)} ({len(refusals)/len(data)*100:.1f}%)")
print()

for i, r in enumerate(refusals[:3]):
    print(f"=== Refusal Example {i+1} ===")
    for m in r["messages"]:
        role = m["role"]
        content = m["content"]
        if role == "system":
            print(f"[system]: {content[:100]}...")
        elif role == "user":
            # Show just the question part
            lines = content.split("\n")
            question_line = [l for l in lines if "pytanie" in l.lower()]
            if question_line:
                print(f"[user question]: {question_line[0]}")
            else:
                print(f"[user]: ...{content[-200:]}")
        elif role == "assistant":
            print(f"[assistant]: {content}")
    print()

# Token-level analysis with real tokenizer check
print("=== TOKENIZER ANALYSIS ===")
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("utter-project/EuroLLM-9B-Instruct", trust_remote_code=True)
    
    total_truncated = 0
    prompt_token_lens = []
    response_token_lens = []
    full_token_lens = []
    
    for item in data[:100]:  # Sample first 100
        msgs = item["messages"]
        system_content = ""
        user_content = ""
        response = ""
        for m in msgs:
            if m["role"] == "system":
                system_content = m["content"]
            elif m["role"] == "user":
                user_content = m["content"]
            elif m["role"] == "assistant":
                response = m["content"]
        
        prompt = ""
        if system_content:
            prompt += f"<|im_start|>system\n{system_content}<|im_end|>\n"
        prompt += f"<|im_start|>user\n{user_content}<|im_end|>\n"
        prompt += f"<|im_start|>assistant\n"
        
        full_text = prompt + response + tokenizer.eos_token
        
        prompt_tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        response_tokens = tokenizer(response, add_special_tokens=False)["input_ids"]
        full_tokens = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        
        prompt_token_lens.append(len(prompt_tokens))
        response_token_lens.append(len(response_tokens))
        full_token_lens.append(len(full_tokens))
        
        if len(full_tokens) > 512:
            total_truncated += 1
    
    print(f"Analyzed first {len(prompt_token_lens)} samples with real tokenizer:")
    print(f"Prompt tokens:   avg={sum(prompt_token_lens)/len(prompt_token_lens):.0f}, min={min(prompt_token_lens)}, max={max(prompt_token_lens)}")
    print(f"Response tokens: avg={sum(response_token_lens)/len(response_token_lens):.0f}, min={min(response_token_lens)}, max={max(response_token_lens)}")
    print(f"Full tokens:     avg={sum(full_token_lens)/len(full_token_lens):.0f}, min={min(full_token_lens)}, max={max(full_token_lens)}")
    print(f"Truncated at 512: {total_truncated} / {len(full_token_lens)} ({total_truncated/len(full_token_lens)*100:.1f}%)")
    
    # Distribution of full lengths
    under_256 = sum(1 for l in full_token_lens if l <= 256)
    under_384 = sum(1 for l in full_token_lens if 256 < l <= 384)
    under_512 = sum(1 for l in full_token_lens if 384 < l <= 512)
    over_512 = sum(1 for l in full_token_lens if l > 512)
    print(f"\nDistribution: <=256: {under_256}, 257-384: {under_384}, 385-512: {under_512}, >512: {over_512}")
    
except Exception as e:
    print(f"Could not load tokenizer: {e}")
    print("Falling back to character-based estimation (chars/3.5)")
