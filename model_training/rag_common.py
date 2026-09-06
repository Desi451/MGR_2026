from datetime import datetime
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)
from peft import PeftModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
RERANKER_MODEL = "sdadas/polish-reranker-large-ranknet"

SEED = 42
VAL_SIZE = 0.1
NUM_QUESTIONS = 100
REFUSAL_QUOTA = 0.20
CANDIDATES_K = 5
TOP_K = 1
MAX_NEW_TOKENS = 512
REPETITION_PENALTY = 1.05

_REFUSAL_PATTERNS = [
    "brak takich informacji",
    "nie mog",
    "nie posiadam",
    "przekazany fragment",
    "na podstawie dostarczonego kontekstu",
    "dostarczony kontekst nie zawiera",
    "nie precyzują",
    "nie precyzuje",
    "nie zawiera",
    "nie zostało opisane",
    "nie ma informacji",
]


class RAGRetriever:
    def __init__(self, index_path: str, chunks_path: str, device):
        import faiss

        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=device)
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.doc_chunks = json.load(f)
        print(f"Retriever: {len(self.doc_chunks)} chunków, indeks {self.index.ntotal} wektorów")

    def retrieve(self, query: str) -> list:
        embedding = self.embedding_model.encode(
            [f"query: {query}"], normalize_embeddings=True
        ).astype(np.float32)
        _, indices = self.index.search(embedding, CANDIDATES_K)
        return [self.doc_chunks[i] for i in indices[0] if 0 <= i < len(self.doc_chunks)]


def load_jsonl(file_path: str) -> list:
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_raw_question(user_content: str) -> str:
    marker = "Pytanie:"
    i = user_content.find(marker)
    return user_content[i + len(marker):].strip() if i >= 0 else user_content.strip()


def extract_expected_context(user_content: str) -> str:
    start = user_content.find("Kontekst:\n")
    end = user_content.find("\n\nPytanie:", start)
    if start < 0 or end < 0:
        return ""
    return user_content[start + len("Kontekst:\n"):end].strip()


def context_hit(expected_context: str, chunks: list) -> bool:
    if not expected_context or not chunks:
        return False
    prefix = expected_context[:120].strip()
    return any(prefix in chunk or chunk[:120] in expected_context for chunk in chunks)


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in _REFUSAL_PATTERNS)


def get_split_indices(n_rows: int) -> dict:
    from datasets import Dataset

    probe = Dataset.from_dict({"idx": list(range(n_rows))})
    parts = probe.train_test_split(test_size=VAL_SIZE, seed=SEED)
    return {"train": set(parts["train"]["idx"]), "val": set(parts["test"]["idx"])}


def sample_questions(dataset: list, num_questions: int = NUM_QUESTIONS) -> list:
    random.seed(SEED)
    val = get_split_indices(len(dataset))["val"]

    answerable, refusals = [], []
    for i, item in enumerate(dataset):
        if i not in val:
            continue
        item = dict(item)
        item["dataset_index"] = i
        target = refusals if any(
            is_refusal(m["content"]) for m in item["messages"] if m["role"] == "assistant"
        ) else answerable
        target.append(item)

    n_refusal = round(num_questions * REFUSAL_QUOTA)
    n_answerable = num_questions - n_refusal
    if len(refusals) < n_refusal or len(answerable) < n_answerable:
        raise ValueError(
            f"Pula walidacyjna nie utrzyma kwoty {REFUSAL_QUOTA:.0%}: potrzeba {n_refusal} "
            f"odmów i {n_answerable} merytorycznych, dostępne {len(refusals)} i {len(answerable)}."
        )

    sampled = random.sample(refusals, n_refusal) + random.sample(answerable, n_answerable)
    sampled.sort(key=lambda x: x["dataset_index"])
    print(f"Pula walidacyjna: {len(answerable)} merytorycznych, {len(refusals)} odmów")
    print(f"Wylosowano warstwowo: {n_answerable} + {n_refusal} = {num_questions} pytań (seed={SEED})")
    return sampled


def read_prompt_parts(dataset_path: str) -> tuple:
    with open(dataset_path, "r", encoding="utf-8") as f:
        messages = json.loads(f.readline())["messages"]
    system_message = next((m["content"] for m in messages if m["role"] == "system"), "")
    user = next((m["content"] for m in messages if m["role"] == "user"), "")
    i = user.find("Kontekst:")
    return system_message, (user[:i] if i >= 0 else "")


def build_prompt(question: str, context: str, system_message: str,
                 style: str, user_prefix: str) -> str:
    user_content = f"{user_prefix}Kontekst:\n{context}\n\nPytanie: {question}"

    if style == "llama3":
        sys_part = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_message}<|eot_id|>\n"
            if system_message else "<|begin_of_text|>"
        )
        return (f"{sys_part}<|start_header_id|>user<|end_header_id|>\n\n{user_content}<|eot_id|>\n"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n")

    sys_part = f"<|im_start|>system\n{system_message}<|im_end|>\n" if system_message else ""
    return f"{sys_part}<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"


class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = set(stop_token_ids)

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return input_ids[0][-1].item() in self.stop_token_ids


def generate_response(model, tokenizer, prompt: str) -> str:
    inputs = {k: v.to(model.device) for k, v in tokenizer(prompt, return_tensors="pt").items()}
    input_length = inputs["input_ids"].shape[1]

    vocab = tokenizer.get_vocab()
    stop_token_ids = {tokenizer.eos_token_id}
    stop_token_ids.update(vocab[t] for t in ("<|im_end|>", "<|eot_id|>", "</s>") if t in vocab)
    stop_token_ids = list(stop_token_ids - {None})

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_token_ids,
            stopping_criteria=StoppingCriteriaList([StopOnTokens(stop_token_ids)]),
            repetition_penalty=REPETITION_PENALTY,
        )

    return tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True).strip()


def calculate_similarity(text1: str, text2: str, sim_model) -> float:
    if not text1 or not text2:
        return 0.0
    emb1 = sim_model.encode([f"query: {text1}"], convert_to_tensor=True)
    emb2 = sim_model.encode([f"query: {text2}"], convert_to_tensor=True)
    return torch.nn.functional.cosine_similarity(emb1, emb2).item()


def run_evaluation(base_model_name: str, adapter_path: str, output_dir: str, domain: str,
                   prompt_style: str, set_pad_to_eos: bool = True,
                   extra_model_kwargs: dict = None) -> str:
    dataset_path = os.path.join(
        PROJECT_ROOT, "Dastaset_pipeline", "4.dataset", "output",
        "jsonl_with_context", f"dataset_{domain}_with_ctx.jsonl",
    )
    faiss_index_path = os.path.join(PROJECT_ROOT, "RAG_NEW", domain, "preprocessing_faiss_index.bin")
    doc_chunks_path = os.path.join(PROJECT_ROOT, "RAG_NEW", domain, "preprocessing_doc_chunks.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie: {device}")

    system_message, user_prefix = read_prompt_parts(dataset_path)
    retriever = RAGRetriever(faiss_index_path, doc_chunks_path, device)

    if PROJECT_ROOT not in sys.path:
        sys.path.append(PROJECT_ROOT)
    from RAG_NEW.cross_encoder.reranker import CrossEncoderReranker

    reranker = CrossEncoderReranker(RERANKER_MODEL, device)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if set_pad_to_eos and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = dict(
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    if extra_model_kwargs:
        model_kwargs.update(extra_model_kwargs)

    print(f"Ładowanie {base_model_name} + adapter {adapter_path}")
    model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs), adapter_path
    )
    model.eval()

    test_samples = sample_questions(load_jsonl(dataset_path))

    results_list = []
    for i, sample in enumerate(tqdm(test_samples, desc="Testowanie RAG"), 1):
        messages = sample["messages"]
        user_content = next((m["content"] for m in messages if m["role"] == "user"), "").strip()
        expected_answer = next((m["content"] for m in messages if m["role"] == "assistant"), "").strip()
        if not user_content or not expected_answer:
            continue

        raw_question = extract_raw_question(user_content)
        expected_context = extract_expected_context(user_content)

        chunks = reranker.rerank(raw_question, retriever.retrieve(raw_question), top_k=TOP_K)
        retrieved_context = "\n---\n".join(chunks)

        prompt = build_prompt(raw_question, retrieved_context, system_message,
                              prompt_style, user_prefix)
        generated = generate_response(model, tokenizer, prompt)
        similarity = calculate_similarity(generated, expected_answer, retriever.embedding_model)

        results_list.append({
            "question_id": i,
            "dataset_index": sample["dataset_index"],
            "raw_question": raw_question,
            "expected_context": expected_context,
            "retrieved_context": retrieved_context,
            "rag_context_hit": context_hit(expected_context, chunks),
            "expected_answer": expected_answer,
            "generated_answer": generated,
            "expected_is_refusal": is_refusal(expected_answer),
            "generated_is_refusal": is_refusal(generated),
            "similarity_score": round(similarity, 4),
        })

    n = len(results_list)
    avg_similarity = float(np.mean([r["similarity_score"] for r in results_list]))
    n_hits = sum(r["rag_context_hit"] for r in results_list)
    refusal_rate = float(np.mean([r["generated_is_refusal"] for r in results_list]))

    print(f"\n--- Podsumowanie ({domain}) ---")
    print(f"Przetestowano pytań:                {n}")
    print(f"Średnie podobieństwo semantyczne:   {avg_similarity:.4f}")
    print(f"Odsetek odmów w wygenerowanych:     {refusal_rate:.4f}")
    print(f"RAG Precision@{TOP_K}:                   {n_hits / n:.4f}  ({n_hits}/{n} trafień)")

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(
        output_dir, f"test_{domain}_rag_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": {
                "domain": domain,
                "model_tested": adapter_path,
                "base_model": base_model_name,
                "reranker": RERANKER_MODEL,
                "num_questions": n,
                "refusal_quota": REFUSAL_QUOTA,
                "avg_similarity_score": round(avg_similarity, 4),
                "rag_precision_at_k": round(n_hits / n, 4),
                "rag_hits_count": n_hits,
                "refusal_rate": round(refusal_rate, 4),
                "seed": SEED,
                "timestamp": datetime.now().isoformat(),
            },
            "results": results_list,
        }, f, ensure_ascii=False, indent=4)

    print(f"\nWyniki rag zapisano w: {output_file}")
    return output_file


def run_cli(description: str, base_model: str, model_dir: str, prompt_style: str,
            domain: str = None, set_pad_to_eos: bool = True,
            extra_model_kwargs: dict = None) -> None:
    parser = argparse.ArgumentParser(description=description)
    if domain is None:
        parser.add_argument("--domain", required=True, choices=["uokik", "rynek", "opieka_v2"])
    args = parser.parse_args()

    domain = domain or args.domain
    adapter_path = os.path.join(model_dir, f"model_{domain}_lr4e5")
    if not os.path.isdir(adapter_path):
        parser.error(f"Adapter LoRA nie istnieje: {adapter_path}")

    run_evaluation(
        base_model_name=base_model,
        adapter_path=adapter_path,
        output_dir=os.path.join(model_dir, "test_results"),
        domain=domain,
        prompt_style=prompt_style,
        set_pad_to_eos=set_pad_to_eos,
        extra_model_kwargs=extra_model_kwargs,
    )
