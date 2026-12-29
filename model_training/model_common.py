import torch
from transformers import BitsAndBytesConfig

COMPUTE_DTYPE = (
    torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
)


def build_quantization_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=True,
    )


def render_prompt(tokenizer, system_content: str, user_content: str) -> str:
    messages = [{"role": "user", "content": user_content}]
    if system_content:
        messages.insert(0, {"role": "system", "content": system_content})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def tokenize_example(tokenizer, prompt: str, response: str, max_length: int) -> dict:
    # The chat template already contains BOS, so the tokenizer must not add another one.
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    input_ids = tokenizer(prompt + response + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    if input_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Prompt tokenization is not a prefix of the full example tokenization")
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
    return {
        "input_ids": input_ids[:max_length],
        "attention_mask": [1] * len(input_ids[:max_length]),
        "labels": labels[:max_length],
    }
