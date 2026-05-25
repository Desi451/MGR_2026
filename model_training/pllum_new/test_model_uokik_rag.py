# -*- coding: utf-8 -*-
"""
Test RAG dla fine-tunowanego modelu Llama-PLLuM-8B-instruct (pllum_new / model_uokik_v4).

Funkcje:
  - Ścieżki na pllum_new/model_uokik_v4
  - System message pobierany z datasetu (nie hardcodowany)
  - Dataset: dataset_uokik_with_ctx.jsonl
  - raw_question ekstrahowany z pola 'user' (wyłącznie pytanie, bez kontekstu)
  - expected_context ekstrahowany z pola 'user' datasetu (do oceny trafności RAG)
  - RAGRetriever zwraca listę (chunk_idx, chunk_text, distance) dla pełnej diagnostyki
  - Ocena RAG: context_hit (czy oczek. kontekst jest wśród pobranych chunków)
  - Metryki w raporcie: avg_similarity, rag_precision_at_k
  - Wyniki zapisywane do pllum_new/test_results/
"""

from datetime import datetime
import json
import random
import re
import torch
from tqdm import tqdm
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)
from peft import PeftModel

# --- KONFIGURACJA ---
BASE_MODEL_NAME = "CYFRAGOVPL/Llama-PLLuM-8B-instruct"
MODEL_PATH = os.getenv(
    "PLLUM_NEW_ADAPTER_PATH",
    "d:/MGR_2026/model_training/pllum_new/model_uokik_v4",
)

# Dataset zoptymalizowany (ten sam co użyty do fine-tuningu)
DATASET_PATH = "d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_uokik_with_ctx.jsonl"

FAISS_INDEX_PATH = "d:/MGR_2026/RAG_NEW/uokik/preprocessing_faiss_index.bin"
DOC_CHUNKS_PATH  = "d:/MGR_2026/RAG_NEW/uokik/preprocessing_doc_chunks.json"

TOP_K_RETRIEVER = 5
NUM_QUESTIONS_TO_TEST = int(os.getenv("TEST_NUM_QUESTIONS", "100"))
TEST_OUTPUT_DIR = "d:/MGR_2026/model_training/pllum_new/test_results"
SEED = 42

# Wzorce odmów — model został wytrenowany na tych frazach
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

DOMAIN = "uokik"

def get_system_message_from_dataset(dataset_path: str) -> str:
    with open(dataset_path, "r", encoding="utf-8") as f:
        first = json.loads(f.readline())
    for msg in first["messages"]:
        if msg["role"] == "system":
            return msg["content"]
    return ""


class RAGRetriever:
    def __init__(self, index_path: str, chunks_path: str, device):
        print("Inicjalizacja RAGRetrievera...")
        self.device = device
        self.embedding_model = SentenceTransformer(
            "intfloat/multilingual-e5-large",
            device=self.device,
        )
        import faiss
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.doc_chunks = json.load(f)
        print(f"Załadowano {len(self.doc_chunks)} chunków wiedzy.")

    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVER) -> dict:
        import faiss
        import numpy as np
        
        q_text = f"query: {query}"
        query_embedding = self.embedding_model.encode([q_text], normalize_embeddings=True).astype(np.float32)
        distances, indices = self.index.search(query_embedding, top_k)
        hits = []
        context_parts = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx != -1 and idx < len(self.doc_chunks):
                chunk_text = self.doc_chunks[idx]
                hits.append({
                    "rank": rank + 1,
                    "chunk_idx": int(idx),
                    "distance": round(float(dist), 6),
                    "chunk_text": chunk_text,
                })
                context_parts.append(chunk_text)
        return {
            "context_str": "\n---\n".join(context_parts),
            "hits": hits,
        }


def load_jsonl(file_path: str) -> list:
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_raw_question(user_content: str) -> str:
    match = re.search(r"Pytanie:\s*(.+)$", user_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return user_content.strip()


def extract_expected_context(user_content: str) -> str:
    match = re.search(r"Kontekst:\n(.+?)\n\nPytanie:", user_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def compute_context_hit(expected_context: str, hits: list) -> dict:
    if not expected_context or not hits:
        return {"context_hit": False, "best_match_rank": None, "match_type": "none"}

    expected_prefix = expected_context[:120].strip()

    for hit in hits:
        chunk = hit["chunk_text"]
        if expected_prefix in chunk or chunk[:120] in expected_context:
            return {
                "context_hit": True,
                "best_match_rank": hit["rank"],
                "match_type": "prefix",
            }
    return {"context_hit": False, "best_match_rank": None, "match_type": "none"}


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in _REFUSAL_PATTERNS)


def sample_questions(dataset: list, num_questions: int, seed: int = SEED) -> list:
    random.seed(seed)
    answerable = [
        item for item in dataset
        if not any(
            is_refusal(m["content"])
            for m in item["messages"]
            if m["role"] == "assistant"
        )
    ]
    n_answerable = min(num_questions, len(answerable))
    sampled_answerable = random.sample(answerable, n_answerable)
    print(f"Próbek z odpowiedzią (non-refusal): {len(answerable)} / {len(dataset)}")
    print(f"Wylosowano do testu RAG: {len(sampled_answerable)} pytań")
    return sampled_answerable


def build_prompt(question: str, context: str, system_message: str) -> str:
    user_content = f"Kontekst:\n{context}\n\nPytanie: {question}"
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_message}<|eot_id|>\n"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_content}<|eot_id|>\n"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = set(stop_token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return input_ids[0][-1].item() in self.stop_token_ids


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_length = inputs["input_ids"].shape[1]

    stop_token_ids = [
        tid for tid in [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        ]
        if tid is not None and tid >= 0
    ]
    stopping_criteria = StoppingCriteriaList([StopOnTokens(stop_token_ids)])

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            top_p=1.0,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_token_ids,
            stopping_criteria=stopping_criteria,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2,
        )

    response_tokens = outputs[0][input_length:]
    return tokenizer.decode(response_tokens, skip_special_tokens=True).strip()


def calculate_similarity(text1: str, text2: str, sim_model) -> float:
    if not text1 or not text2:
        return 0.0
    emb1 = sim_model.encode([text1], convert_to_tensor=True)
    emb2 = sim_model.encode([text2], convert_to_tensor=True)
    return torch.nn.functional.cosine_similarity(emb1, emb2).item()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    system_message = get_system_message_from_dataset(DATASET_PATH)
    print(f"\nSystem message (pierwsze 100 znaków): {system_message[:100]}...")

    rag_retriever = RAGRetriever(
        index_path=FAISS_INDEX_PATH,
        chunks_path=DOC_CHUNKS_PATH,
        device=device,
    )

    print(f"\nŁadowanie tokenizera: {BASE_MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"pad_token: {repr(tokenizer.pad_token)} (id={tokenizer.pad_token_id})")
    print(f"eos_token: {repr(tokenizer.eos_token)} (id={tokenizer.eos_token_id})")

    print(f"\nŁadowanie modelu bazowego: {BASE_MODEL_NAME}...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        pretraining_tp=1,
    )

    print(f"Ładowanie adaptera LoRA z: {MODEL_PATH}...")
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    model.eval()
    print("Model gotowy.\n")

    print("Ładowanie modelu podobieństwa semantycznego...")
    similarity_model = SentenceTransformer("intfloat/multilingual-e5-large", device=device)

    print(f"\nWczytywanie datasetu: {DATASET_PATH}")
    dataset = load_jsonl(DATASET_PATH)
    print(f"Łącznie próbek w datasecie: {len(dataset)}")

    test_samples = sample_questions(dataset, NUM_QUESTIONS_TO_TEST)
    print(f"Wylosowano do testu: {len(test_samples)} pytań (seed={SEED})\n")

    results_list = []
    similarities = []
    context_hits = []

    for i, sample in enumerate(tqdm(test_samples, desc="Testowanie RAG"), 1):
        messages = sample.get("messages", [])

        user_content = next((m["content"] for m in messages if m["role"] == "user"), "").strip()
        expected_answer = next((m["content"] for m in messages if m["role"] == "assistant"), "").strip()

        if not user_content or not expected_answer:
            continue

        raw_question = extract_raw_question(user_content)
        expected_context = extract_expected_context(user_content)

        rag_result = rag_retriever.retrieve(raw_question)
        retrieved_context_str = rag_result["context_str"]
        hits = rag_result["hits"]

        hit_info = compute_context_hit(expected_context, hits)
        context_hits.append(hit_info["context_hit"])

        prompt = build_prompt(raw_question, retrieved_context_str, system_message)
        generated = generate_response(model, tokenizer, prompt)
        similarity = calculate_similarity(generated, expected_answer, similarity_model)
        similarities.append(similarity)

        results_list.append({
            "question_id": i,
            "raw_question": raw_question,
            "expected_context": expected_context,
            "rag_hits": hits,
            "rag_context_hit": hit_info["context_hit"],
            "rag_best_match_rank": hit_info["best_match_rank"],
            "rag_match_type": hit_info["match_type"],
            "expected_answer": expected_answer,
            "generated_answer": generated,
            "similarity_score": round(similarity, 4),
        })

    avg_similarity = float(np.mean(similarities)) if similarities else 0.0
    rag_precision = float(np.mean(context_hits)) if context_hits else 0.0
    n_hits = sum(context_hits)

    print(f"\n--- Podsumowanie Testu RAG ---")
    print(f"Przetestowano pytań:                {len(results_list)}")
    print(f"Średnie podobieństwo semantyczne:   {avg_similarity:.4f}")
    print(f"RAG Precision@{5}:             {rag_precision:.4f}  ({n_hits}/{len(context_hits)} trafień)")

    final_result = {
        "metadata": {
            "test_type": "RAG_EVALUATION",
            "model_tested": MODEL_PATH,
            "base_model": BASE_MODEL_NAME,
            "dataset_questions": DATASET_PATH,
            "faiss_index": FAISS_INDEX_PATH,
            "doc_chunks_path": DOC_CHUNKS_PATH,
            "top_k_retriever": 5,
            "num_questions": len(results_list),
            "avg_similarity_score": round(avg_similarity, 4),
            "rag_precision_at_k": round(rag_precision, 4),
            "rag_hits_count": n_hits,
            "seed": SEED,
            "timestamp": datetime.now().isoformat(),
        },
        "results": results_list,
    }

    os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(TEST_OUTPUT_DIR, f"test_uokik_rag_{timestamp}.json")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=4)

    print(f"\n✅ Wyniki RAG zapisano w: {output_file}")


if __name__ == "__main__":
    main()
