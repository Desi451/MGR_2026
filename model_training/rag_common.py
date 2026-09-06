from datetime import datetime
import argparse
import json
import math
import os
import random
import re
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
RERANKER_MODEL = "sdadas/polish-reranker-roberta-v3"
SEED = 42

TOP_K = 1
FAISS_TOP_K = 5
RETRIEVE_K = 20
RRF_K = 60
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

POLISH_STOP_WORDS = {
    "i", "w", "na", "z", "do", "o", "że", "się", "jest", "a", "po", "za", "jak", "to", "dla",
    "wraz", "oraz", "lub", "czy", "ale", "bo", "gdy", "tu", "tam", "tylko", "te", "ta",
    "ten", "tych", "tym", "tej", "taki", "takie", "takich", "przez", "przy", "pod", "nad",
    "przed", "czyli", "jego", "jej", "ich", "go", "ci", "mu", "im", "we", "ze", "od",
}


def clean_and_tokenize(text: str) -> list:
    text = re.sub(r"[^\w\s\-_]", " ", text.lower())
    return [t for t in text.split() if t not in POLISH_STOP_WORDS and len(t) > 1]


class BM25:
    def __init__(self, corpus: list, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_lengths = []
        self.doc_token_counts = []
        self.postings = {}

        doc_freqs = {}
        total_len = 0
        for doc_idx, doc in enumerate(corpus):
            tokens = clean_and_tokenize(doc)
            self.doc_lengths.append(len(tokens))
            total_len += len(tokens)

            term_freqs = {}
            for token in tokens:
                term_freqs[token] = term_freqs.get(token, 0) + 1
            self.doc_token_counts.append(term_freqs)

            for token in term_freqs:
                doc_freqs[token] = doc_freqs.get(token, 0) + 1
                self.postings.setdefault(token, set()).add(doc_idx)

        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size else 0.0
        self.idfs = {
            term: math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in doc_freqs.items()
        }

    def search(self, query: str, top_k: int) -> list:
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        for q_token in clean_and_tokenize(query):
            idf = self.idfs.get(q_token)
            if idf is None:
                continue
            for doc_idx in self.postings[q_token]:
                tf = self.doc_token_counts[doc_idx].get(q_token, 0)
                if tf == 0:
                    continue
                norm = 1.0 - self.b + self.b * (self.doc_lengths[doc_idx] / self.avg_doc_len)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)

        order = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in order if scores[i] > 0]


class RAGRetriever:

    def __init__(self, index_path: str, chunks_path: str, device):
        import faiss

        self.device = device
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=device)
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.doc_chunks = json.load(f)
        self.bm25 = BM25(self.doc_chunks)
        print(f"Retriever: {len(self.doc_chunks)} chunków, indeks {self.index.ntotal} wektorów")

    def retrieve(self, query: str, top_k: int, use_bm25: bool = True) -> list:
        embedding = self.embedding_model.encode(
            [f"query: {query}"], normalize_embeddings=True
        ).astype(np.float32)
        _, faiss_indices = self.index.search(embedding, RETRIEVE_K)
        rankings = [[int(i) for i in faiss_indices[0] if 0 <= i < len(self.doc_chunks)]]
        if use_bm25:
            rankings.append(self.bm25.search(query, top_k=RETRIEVE_K))

        rrf_scores = {}
        for ranking in rankings:
            for rank, doc_idx in enumerate(ranking, 1):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (RRF_K + rank)

        best = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
        return [self.doc_chunks[i] for i in best]


def load_jsonl(file_path: str) -> list:
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_raw_question(user_content: str) -> str:
    match = re.search(r"Pytanie:\s*(.+)$", user_content, re.DOTALL)
    return match.group(1).strip() if match else user_content.strip()


def extract_expected_context(user_content: str) -> str:
    match = re.search(r"Kontekst:\n(.+?)\n\nPytanie:", user_content, re.DOTALL)
    return match.group(1).strip() if match else ""


def context_hit(expected_context: str, chunks: list) -> bool:
    if not expected_context or not chunks:
        return False
    prefix = expected_context[:120].strip()
    return any(prefix in chunk or chunk[:120] in expected_context for chunk in chunks)


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in _REFUSAL_PATTERNS)


def get_split_indices(n_rows: int, seed: int = SEED, test_size: float = 0.1) -> dict:
    from datasets import Dataset

    probe = Dataset.from_dict({"idx": list(range(n_rows))})
    parts = probe.train_test_split(test_size=test_size, seed=seed)
    return {"train": set(parts["train"]["idx"]), "val": set(parts["test"]["idx"])}


def sample_questions(dataset: list, num_questions: int, seed: int = SEED,
                     split: str = "all", refusal_quota: float = None) -> list:
    if split not in {"all", "train", "val"}:
        raise ValueError(f"split musi być 'all' | 'train' | 'val', otrzymano {split!r}")

    random.seed(seed)

    indexed = list(enumerate(dataset))
    if split != "all":
        wanted = get_split_indices(len(dataset))[split]
        indexed = [(i, item) for i, item in indexed if i in wanted]

    answerable, refusals = [], []
    for i, item in indexed:
        item = dict(item)
        item["dataset_index"] = i
        target = refusals if any(
            is_refusal(m["content"]) for m in item["messages"] if m["role"] == "assistant"
        ) else answerable
        target.append(item)

    print(f"Pula '{split}': {len(indexed)}/{len(dataset)} próbek "
          f"({len(answerable)} merytorycznych, {len(refusals)} odmów)")

    if refusal_quota is None:
        pool = sorted(answerable + refusals, key=lambda x: x["dataset_index"])
        sampled = random.sample(pool, min(num_questions, len(pool)))
        print(f"Wylosowano {len(sampled)} pytań (seed={seed})")
    else:
        if not 0.0 <= refusal_quota <= 1.0:
            raise ValueError(f"refusal_quota musi leżeć w [0, 1], otrzymano {refusal_quota!r}")
        n_refusal = round(num_questions * refusal_quota)
        n_answerable = num_questions - n_refusal
        if len(refusals) < n_refusal or len(answerable) < n_answerable:
            raise ValueError(
                f"Pula '{split}' nie utrzyma kwoty {refusal_quota:.0%}: potrzeba "
                f"{n_refusal} odmów i {n_answerable} merytorycznych, dostępne "
                f"{len(refusals)} i {len(answerable)}."
            )
        sampled = random.sample(refusals, n_refusal) + random.sample(answerable, n_answerable)
        print(f"Wylosowano warstwowo: {n_answerable} merytorycznych + {n_refusal} odmów "
              f"= {num_questions} pytań, kwota {refusal_quota:.0%} (seed={seed})")

    sampled.sort(key=lambda x: x["dataset_index"])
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

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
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


def run_evaluation(
    base_model_name: str,
    adapter_path: str,
    output_dir: str,
    prompt_style: str,
    domain: str = None,
    num_questions: int = 100,
    set_pad_to_eos: bool = True,
    extra_model_kwargs: dict = None,
    split: str = "val",
    refusal_quota: float = None,
    use_bm25: bool = True,
    run_tag: str = None,
) -> str:
    if domain is None:
        match = re.search(r"model_(uokik|rynek|opieka_v2|opieka)", adapter_path)
        if not match:
            raise ValueError(f"Nie można wykryć domeny ze ścieżki adaptera: {adapter_path!r}")
        domain = match.group(1)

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

    dataset = load_jsonl(dataset_path)
    test_samples = sample_questions(dataset, num_questions, split=split,
                                    refusal_quota=refusal_quota)

    results_list = []
    for i, sample in enumerate(tqdm(test_samples, desc="Testowanie RAG"), 1):
        messages = sample.get("messages", [])
        user_content = next((m["content"] for m in messages if m["role"] == "user"), "").strip()
        expected_answer = next((m["content"] for m in messages if m["role"] == "assistant"), "").strip()
        if not user_content or not expected_answer:
            continue

        raw_question = extract_raw_question(user_content)
        expected_context = extract_expected_context(user_content)

        candidates = retriever.retrieve(raw_question, top_k=FAISS_TOP_K, use_bm25=use_bm25)
        chunks = reranker.rerank(raw_question, candidates, top_k=TOP_K)
        retrieved_context = "\n---\n".join(chunks)

        prompt = build_prompt(raw_question, retrieved_context, system_message,
                              prompt_style, user_prefix)
        generated = generate_response(model, tokenizer, prompt)
        similarity = calculate_similarity(generated, expected_answer, retriever.embedding_model)

        results_list.append({
            "question_id": i,
            "dataset_index": sample.get("dataset_index"),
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
    avg_similarity = float(np.mean([r["similarity_score"] for r in results_list])) if n else 0.0
    n_hits = sum(r["rag_context_hit"] for r in results_list)
    refusal_rate = float(np.mean([r["generated_is_refusal"] for r in results_list])) if n else 0.0

    print(f"\n--- Podsumowanie ({domain} | pula '{split}') ---")
    print(f"Przetestowano pytań:                {n}")
    print(f"Średnie podobieństwo semantyczne:   {avg_similarity:.4f}")
    print(f"Odsetek odmów w wygenerowanych:     {refusal_rate:.4f}")
    print(f"RAG Precision@{TOP_K}:                   {n_hits / n if n else 0:.4f}  ({n_hits}/{n} trafień)")

    final_result = {
        "metadata": {
            "test_type": "RAG_EVALUATION",
            "run_tag": run_tag,
            "domain": domain,
            "model_tested": adapter_path,
            "base_model": base_model_name,
            "dataset_questions": dataset_path,
            "split": split,
            "refusal_quota": refusal_quota,
            "use_bm25": use_bm25,
            "use_reranker": True,
            "reranker_model": RERANKER_MODEL,
            "top_k_retriever": TOP_K,
            "faiss_top_k": FAISS_TOP_K,
            "num_questions": n,
            "avg_similarity_score": round(avg_similarity, 4),
            "rag_precision_at_k": round(n_hits / n, 4) if n else None,
            "rag_hits_count": n_hits,
            "refusal_rate": round(refusal_rate, 4),
            "seed": SEED,
            "timestamp": datetime.now().isoformat(),
        },
        "results": results_list,
    }

    os.makedirs(output_dir, exist_ok=True)
    tag = f"_{run_tag}" if run_tag else ""
    output_file = os.path.join(
        output_dir, f"test_{domain}_rag{tag}_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=4)

    print(f"\nWyniki rag zapisano w: {output_file}")
    return output_file


def run_cli(description: str, base_model: str, default_adapter: str, output_dir: str,
            prompt_style: str, domain: str = None, set_pad_to_eos: bool = True,
            extra_model_kwargs: dict = None) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--base-model", default=base_model)
    parser.add_argument("--adapter-path", default=default_adapter)
    parser.add_argument("--output-dir", default=output_dir)
    parser.add_argument("--num-questions", type=int,
                        default=int(os.getenv("TEST_NUM_QUESTIONS", "100")))
    parser.add_argument("--split", choices=["all", "train", "val"], default="val")
    parser.add_argument("--refusal-quota", type=float, default=None,
                        help="Stały udział odmów w próbce, np. 0.20 — losowanie warstwowe")
    parser.add_argument("--no-bm25", action="store_true",
                        help="Wyszukiwanie samym FAISS, bez warstwy leksykalnej (ablacja)")
    parser.add_argument("--run-tag", default=None, help="Etykieta doklejana do nazwy pliku wyników")
    if domain is None:
        parser.add_argument("--domain", default=None,
                            help="uokik|rynek|opieka_v2 (domyślnie wykrywane z adaptera)")
    args = parser.parse_args()

    if not os.path.isdir(args.adapter_path):
        parser.error(f"Adapter LoRA nie istnieje: {args.adapter_path}")

    run_evaluation(
        base_model_name=args.base_model,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        prompt_style=prompt_style,
        domain=domain if domain else args.domain,
        num_questions=args.num_questions,
        set_pad_to_eos=set_pad_to_eos,
        extra_model_kwargs=extra_model_kwargs,
        split=args.split,
        refusal_quota=args.refusal_quota,
        use_bm25=not args.no_bm25,
        run_tag=args.run_tag,
    )
