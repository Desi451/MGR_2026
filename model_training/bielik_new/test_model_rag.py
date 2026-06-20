# -*- coding: utf-8 -*-
"""
Test RAG dla fine-tunowanego modelu Bielik-11B-v3.0-Instruct (bielik_new / model_uokik_v2).

Funkcje:
  - Ścieżki na bielik_new/model_uokik_v2
  - System message pobierany z datasetu (nie hardcodowany)
  - Dataset: dataset_uokik_optimized.jsonl
  - raw_question ekstrahowany z pola 'user' (wyłącznie pytanie, bez kontekstu)
  - expected_context ekstrahowany z pola 'user' datasetu (do oceny trafności RAG)
  - RAGRetriever zwraca listę (chunk_idx, chunk_text, distance) dla pełnej diagnostyki
  - Ocena RAG: context_hit (czy oczek. kontekst jest wśród pobranych chunków)
  - Metryki w raporcie: avg_similarity, rag_precision_at_k
  - pad_token jest ustawiany na eos_token jeśli go brakuje (Bielik)
  - Wyniki zapisywane do bielik_new/test_results/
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
# Domena aktywna: uokik | rynek | opieka
# Żeby zmienić domenę, zaktualizuj MODEL_PATH, DATASET_PATH, FAISS_INDEX_PATH, DOC_CHUNKS_PATH

BASE_MODEL_NAME = os.getenv(
    "BIELIK_BASE_MODEL",
    "speakleash/Bielik-11B-v3.0-Instruct",
)
MODEL_PATH = os.getenv(
    "BIELIK_NEW_ADAPTER_PATH",
    "d:/MGR_2026/model_training/bielik_new/model_uokik_v5",
)

# Auto-wykryj domenę ze ścieżki modelu (np. model_uokik_v5 → uokik)
import re as _re
_domain_match = _re.search(r'model_(uokik|rynek|opieka)', MODEL_PATH)
DOMAIN = _domain_match.group(1) if _domain_match else "uokik"

# Dataset zoptymalizowany (ten sam co użyty do fine-tuningu)
DATASET_PATH = f"d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_{DOMAIN}_with_ctx.jsonl"

FAISS_INDEX_PATH = f"d:/MGR_2026/RAG_NEW/{DOMAIN}/preprocessing_faiss_index.bin"
DOC_CHUNKS_PATH  = f"d:/MGR_2026/RAG_NEW/{DOMAIN}/preprocessing_doc_chunks.json"

TOP_K_RETRIEVER = 1         # ostateczna liczba chunków przekazanych do LLM
USE_RERANKER = int(os.getenv("USE_RERANKER", "1")) == 1
RERANKER_MODEL = os.getenv("RAG_RERANKER_MODEL", "sdadas/polish-reranker-roberta-v3")
FAISS_TOP_K = int(os.getenv("FAISS_TOP_K", "5"))  # ile chunków pobrać z FAISS przed rerankingiem
NUM_QUESTIONS_TO_TEST = int(os.getenv("TEST_NUM_QUESTIONS", "100"))
TEST_OUTPUT_DIR = "d:/MGR_2026/model_training/bielik_new/test_results"
SEED = 42

# Wzorce odmów — model został wytrenowany na tych frazach (dataset_uokik_optimized)
_REFUSAL_PATTERNS = [
    "brak takich informacji",
    "nie mog",          # nie mogę udzielić
    "nie posiadam",     # nie posiadam wystarczających
    "przekazany fragment",  # Przekazany fragment nie obejmuje
    "na podstawie dostarczonego kontekstu",
    "dostarczony kontekst nie zawiera",
    # Nowy sterylny pipeline (nowe formuły rejekcji)
    "nie precyzują",
    "nie precyzuje",
    "nie zawiera",
    "nie zostało opisane",
    "nie ma informacji",
]

# System message pobieramy z pierwszej próbki datasetu (taki sam we wszystkich)
def get_system_message_from_dataset(dataset_path: str) -> str:
    with open(dataset_path, "r", encoding="utf-8") as f:
        first = json.loads(f.readline())
    for msg in first["messages"]:
        if msg["role"] == "system":
            return msg["content"]
    return ""


# --- HYBRYDOWY RETRIEVER (FAISS + BM25 + RRF) ---
import math

POLISH_STOP_WORDS = {
    "i", "w", "na", "z", "do", "o", "że", "się", "jest", "a", "po", "za", "jak", "to", "dla",
    "wraz", "oraz", "lub", "czy", "ale", "bo", "gdy", "tu", "tam", "tylko", "te", "ta", "to",
    "ten", "tych", "tym", "tej", "taki", "takie", "takich", "przez", "przy", "pod", "nad",
    "przed", "czyli", "jego", "jej", "ich", "go", "ci", "mu", "im", "we", "ze", "od", "do"
}

def clean_and_tokenize(text: str) -> list:
    text = text.lower()
    text = re.sub(r'[^\w\s\-_]', ' ', text)
    tokens = text.split()
    return [t for t in tokens if t not in POLISH_STOP_WORDS and len(t) > 1]


class BM25:
    """Implementacja BM25 zoptymalizowana dla języka polskiego."""
    def __init__(self, corpus: list, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.avg_doc_len = 0.0
        
        self.doc_lengths = []
        self.doc_token_counts = []
        self.doc_freqs = {}
        
        total_len = 0
        for doc in corpus:
            tokens = clean_and_tokenize(doc)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_len += doc_len
            
            term_freqs = {}
            for token in tokens:
                term_freqs[token] = term_freqs.get(token, 0) + 1
                
            self.doc_token_counts.append(term_freqs)
            
            for token in term_freqs.keys():
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
                
        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 0.0
        
        self.idfs = {}
        for term, df in self.doc_freqs.items():
            self.idfs[term] = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)

    def get_scores(self, query: str) -> np.ndarray:
        query_tokens = clean_and_tokenize(query)
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        
        for q_token in query_tokens:
            if q_token not in self.idfs:
                continue
            idf = self.idfs[q_token]
            
            for doc_idx in range(self.corpus_size):
                tf = self.doc_token_counts[doc_idx].get(q_token, 0)
                if tf == 0:
                    continue
                
                doc_len = self.doc_lengths[doc_idx]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[doc_idx] += idf * (numerator / denominator)
                
        return scores

    def search(self, query: str, top_k: int = 10) -> list:
        scores = self.get_scores(query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(idx, float(scores[idx])) for idx in top_indices if scores[idx] > 0]


class RAGRetriever:
    def __init__(self, index_path: str, chunks_path: str, device):
        print("Inicjalizacja Hybrydowego RAGRetrievera (FAISS + BM25 + RRF)...")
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
        print(f"  Wymiar indeksu FAISS: {self.index.d}")
        print(f"  Liczba wektorów w indeksie: {self.index.ntotal}")
        
        # Inicjalizacja BM25
        self.bm25 = BM25(self.doc_chunks)
        print("BM25 załadowany pomyślnie.")

    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVER, faiss_retrieve_k: int = 20, bm25_retrieve_k: int = 20, rrf_k: int = 60) -> dict:
        """Pobiera i łączy dokumenty z FAISS i BM25 za pomocą RRF."""
        import faiss
        import numpy as np
        
        # 1. FAISS Search (Dense Semantic)
        q_text = f"query: {query}"
        query_embedding = self.embedding_model.encode([q_text], normalize_embeddings=True).astype(np.float32)
        faiss_distances, faiss_indices = self.index.search(query_embedding, faiss_retrieve_k)
        
        faiss_ranking = []
        for idx in faiss_indices[0]:
            if idx != -1 and idx < len(self.doc_chunks):
                faiss_ranking.append(int(idx))
                
        # 2. BM25 Search (Sparse Lexical)
        bm25_results = self.bm25.search(query, top_k=bm25_retrieve_k)
        bm25_ranking = [idx for idx, _ in bm25_results]
        
        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        
        # Fuzja rankingu FAISS
        for rank_idx, doc_idx in enumerate(faiss_ranking):
            rank = rank_idx + 1
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))
            
        # Fuzja rankingu BM25
        for rank_idx, doc_idx in enumerate(bm25_ranking):
            rank = rank_idx + 1
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))
            
        # 4. Sortowanie po RRF Score
        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Przygotowanie ostatecznych hitów (Top-k)
        hits = []
        context_parts = []
        for rank_idx, (doc_idx, score) in enumerate(sorted_rrf[:top_k]):
            chunk_text = self.doc_chunks[doc_idx]
            hits.append({
                "rank": rank_idx + 1,
                "chunk_idx": int(doc_idx),
                "distance": round(float(score), 6),  # używamy rrf_score jako distance dla kompatybilności wstecznej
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
    """Wyodrębnia samo pytanie z pola 'user' (format: 'Kontekst:\\n...\\n\\nPytanie: ...')."""
    match = re.search(r"Pytanie:\s*(.+)$", user_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback — zwróć całe pole user
    return user_content.strip()


def extract_expected_context(user_content: str) -> str:
    """Wyodrębnia kontekst wymagania z pola 'user' (Historyjka + Kryterium).
    Format: 'Kontekst:\\n<KONTEKST>\\n\\nPytanie: ...'.
    Ten kontekst to 'złoty standard' — to, co RAG powinien zwrócić.
    """
    match = re.search(r"Kontekst:\n(.+?)\n\nPytanie:", user_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def compute_context_hit(expected_context: str, hits: list, similarity_threshold: float = 0.85) -> dict:
    """Sprawdza czy oczekiwany kontekst pokrywa się z pobranym przez RAG.

    Strategia:
      1. Exact substring match — najszybsza, sprawdza czy fragment expected jest w chunka
      2. Prefix match — pierwsze 100 znaków expected musi być w którymś z hitów

    Zwraca:
      - context_hit (bool): czy RAG trafił w odpowiedni chunk
      - best_match_rank (int|None): ranga najlepszego dopasowania (1-indexed)
      - match_type (str): 'exact', 'prefix', 'none'
    """
    if not expected_context or not hits:
        return {"context_hit": False, "best_match_rank": None, "match_type": "none"}

    expected_prefix = expected_context[:120].strip()  # pierwsze ~120 znaków historyjki

    for hit in hits:
        chunk = hit["chunk_text"]
        # Exact: oczekiwany kontekst zawiera się w chunku (lub odwrotnie)
        if expected_prefix in chunk or chunk[:120] in expected_context:
            return {
                "context_hit": True,
                "best_match_rank": hit["rank"],
                "match_type": "prefix",
            }
    return {"context_hit": False, "best_match_rank": None, "match_type": "none"}


def is_refusal(text: str) -> bool:
    """Sprawdza czy odpowiedź asystenta to odmowa (refusal)."""
    t = text.lower()
    return any(p in t for p in _REFUSAL_PATTERNS)


def sample_questions(dataset: list, num_questions: int, seed: int = SEED) -> list:
    """Losuje pytania wyłącznie z puli posiadającej odpowiedź (bez syntetycznych odmów).
    
    Powód naprawy: W teście End-to-End RAG, wyszukiwarka FAISS szuka informacji w całym
    indeksie na podstawie samego zapytania. Zawsze znajdzie oryginalny i poprawny kontekst 
    dla domeny, dlatego syntetyczne odmowy (z wygenerowanym sztucznie fałszywym kontekstem) 
    nie mają szansy zadziałać zgodnie z pierwotnym (mylnym) założeniem i sztucznie zaniżają wynik.
    """
    random.seed(seed)

    answerable = [
        item for item in dataset
        if not any(
            is_refusal(m["content"])
            for m in item["messages"]
            if m["role"] == "assistant"
        )
    ]
    refusals = [
        item for item in dataset
        if any(
            is_refusal(m["content"])
            for m in item["messages"]
            if m["role"] == "assistant"
        )
    ]

    # Pobieramy 100% próbek merytorycznych do testu RAG
    n_answerable = min(num_questions, len(answerable))
    sampled_answerable = random.sample(answerable, n_answerable)

    print(f"Próbek z odpowiedzią (non-refusal): {len(answerable)} / {len(dataset)}")
    print(f"Próbek odmów (refusal, pominięte w teście end-to-end): {len(refusals)} / {len(dataset)}")
    print(f"Wylosowano do testu RAG: {len(sampled_answerable)} pytań wyłącznie merytorycznych")
    
    return sampled_answerable


def build_prompt(question: str, context: str, system_message: str, tokenizer) -> str:
    user_content = f"Kontekst:\n{context}\n\nPytanie: {question}"
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": user_content})
    
    try:
        # Próba automatycznego użycia szablonu czatu zapisanego w tokenizerze
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt
    except Exception:
        # Fallback do ChatML (Bielik) w przypadku braku szablonu w tokenizerze
        sys_part = f"<|im_start|>system\n{system_message}<|im_end|>\n" if system_message else ""
        return (
            f"{sys_part}"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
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

    # Dynamiczne budowanie stop_token_ids na podstawie tokenizera
    stop_tokens = ["<|im_end|>", "<|eot_id|>", "</s>"]
    stop_token_ids = {tokenizer.eos_token_id}
    for token in stop_tokens:
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is not None and tid >= 0:
            stop_token_ids.add(tid)
            
    stop_token_ids = list(stop_token_ids - {None})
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
            repetition_penalty=1.05,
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
    import argparse
    parser = argparse.ArgumentParser(description="Test RAG dla modeli LLM")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_NAME, help="Nazwa lub ścieżka modelu bazowego")
    parser.add_argument("--adapter-path", type=str, default=None, help="Ścieżka do adaptera LoRA")
    parser.add_argument("--domain", type=str, default=None, help="Domena testowa (uokik / rynek / opieka). Jeśli brak, wykrywa z adaptera.")
    parser.add_argument("--num-questions", type=int, default=NUM_QUESTIONS_TO_TEST, help="Liczba pytań do przetestowania")
    parser.add_argument("--output-dir", type=str, default=TEST_OUTPUT_DIR, help="Katalog wyjściowy na wyniki")
    
    args = parser.parse_args()

    # Przypisanie argumentów / dynamiczne wyznaczenie ścieżek
    base_model_name = args.base_model
    
    if args.domain:
        domain = args.domain
        model_path = args.adapter_path if args.adapter_path else f"d:/MGR_2026/model_training/bielik_new/model_{domain}_v5"
    else:
        model_path = args.adapter_path if args.adapter_path else MODEL_PATH
        # Auto-wykryj domenę ze ścieżki modelu (np. model_uokik_v5 → uokik)
        domain_match = re.search(r'model_(uokik|rynek|opieka)', model_path)
        domain = domain_match.group(1) if domain_match else "uokik"

    dataset_path = f"d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_{domain}_with_ctx.jsonl"
    faiss_index_path = f"d:/MGR_2026/RAG_NEW/{domain}/preprocessing_faiss_index.bin"
    doc_chunks_path = f"d:/MGR_2026/RAG_NEW/{domain}/preprocessing_doc_chunks.json"
    num_questions = args.num_questions
    output_dir = args.output_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # System message z datasetu
    system_message = get_system_message_from_dataset(dataset_path)
    print(f"\nSystem message (pierwsze 100 znaków): {system_message[:100]}...")

    rag_retriever = RAGRetriever(
        index_path=faiss_index_path,
        chunks_path=doc_chunks_path,
        device=device,
    )

    reranker = None
    if USE_RERANKER:
        import sys
        root_dir = "d:/MGR_2026"
        if root_dir not in sys.path:
            sys.path.append(root_dir)
        try:
            from RAG_NEW.cross_encoder.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker(model_name=RERANKER_MODEL, device=device)
        except Exception as e:
            print(f"Błąd podczas ładowania CrossEncoderRerankera: {e}")
            print("Kontynuacja bez rerankera...")
            reranker = None

    print(f"\nŁadowanie tokenizera: {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    
    # Dla Bielika (Llama 3) ustawiamy pad_token na eos_token jeśli brakuje
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    print(f"pad_token: {repr(tokenizer.pad_token)} (id={tokenizer.pad_token_id})")
    print(f"eos_token: {repr(tokenizer.eos_token)} (id={tokenizer.eos_token_id})")

    print(f"\nŁadowanie modelu bazowego: {base_model_name}...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    print(f"Ładowanie adaptera LoRA z: {model_path}...")
    model = PeftModel.from_pretrained(base_model, model_path)
    model.eval()
    print("Model gotowy.\n")

    print("Ładowanie modelu podobieństwa semantycznego...")
    similarity_model = SentenceTransformer("intfloat/multilingual-e5-large", device=device)

    print(f"\nWczytywanie datasetu: {dataset_path}")
    dataset = load_jsonl(dataset_path)
    print(f"Łącznie próbek w datasecie: {len(dataset)}")

    test_samples = sample_questions(dataset, num_questions)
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

        # Wyodrębnij samo pytanie (bez kontekstu z datasetu) — dla RAG retrieval
        raw_question = extract_raw_question(user_content)

        # Wyodrębnij oczekiwany kontekst z datasetu — "złoty standard" dla RAG
        expected_context = extract_expected_context(user_content)

        # RAG: pobierz świeży kontekst z FAISS
        retrieval_k = FAISS_TOP_K if (USE_RERANKER and reranker) else TOP_K_RETRIEVER
        rag_result = rag_retriever.retrieve(raw_question, top_k=retrieval_k)
        hits = rag_result["hits"]

        if USE_RERANKER and reranker:
            # Szeregujemy pobranych kandydatów i wybieramy tylko najlepsze
            reranked_hits = reranker.rerank(raw_question, hits, top_k=TOP_K_RETRIEVER)
            if reranked_hits:
                retrieved_context_str = "\n---\n".join([h["chunk_text"] for h in reranked_hits])
                final_hits = reranked_hits
            else:
                retrieved_context_str = ""
                final_hits = []
        else:
            retrieved_context_str = rag_result["context_str"]
            final_hits = hits

        # Sprawdź czy RAG trafił w odpowiedni wymaganie (context hit)
        hit_info = compute_context_hit(expected_context, final_hits)
        context_hits.append(hit_info["context_hit"])

        prompt = build_prompt(raw_question, retrieved_context_str, system_message, tokenizer)
        generated = generate_response(model, tokenizer, prompt)
        similarity = calculate_similarity(generated, expected_answer, similarity_model)
        similarities.append(similarity)

        results_list.append({
            "question_id": i,
            "raw_question": raw_question,
            # --- RAG diagnostics ---
            "expected_context": expected_context,
            "rag_hits": hits,  # lista {rank, chunk_idx, distance, chunk_text}
            "rag_context_hit": hit_info["context_hit"],
            "rag_best_match_rank": hit_info["best_match_rank"],
            "rag_match_type": hit_info["match_type"],
            # --- model output ---
            "expected_answer": expected_answer,
            "generated_answer": generated,
            "similarity_score": round(similarity, 4),
        })

    avg_similarity = float(np.mean(similarities)) if similarities else 0.0
    rag_precision = float(np.mean(context_hits)) if context_hits else 0.0
    n_hits = sum(context_hits)

    print(f"\n--- Podsumowanie Testu RAG ({domain}) ---")
    print(f"Przetestowano pytań:                {len(results_list)}")
    print(f"Średnie podobieństwo semantyczne:   {avg_similarity:.4f}")
    print(f"RAG Precision@{TOP_K_RETRIEVER}:             {rag_precision:.4f}  ({n_hits}/{len(context_hits)} trafień)")
    print(f"  (RAG trafił w wymaganie z datasetu w {n_hits} z {len(context_hits)} przypadków)")

    final_result = {
        "metadata": {
            "test_type": "RAG_EVALUATION",
            "model_tested": model_path,
            "base_model": base_model_name,
            "dataset_questions": dataset_path,
            "faiss_index": faiss_index_path,
            "doc_chunks_path": doc_chunks_path,
            "top_k_retriever": TOP_K_RETRIEVER,
            "use_reranker": USE_RERANKER,
            "reranker_model": RERANKER_MODEL if USE_RERANKER else None,
            "faiss_top_k": FAISS_TOP_K if USE_RERANKER else None,
            "num_questions": len(results_list),
            "avg_similarity_score": round(avg_similarity, 4),
            "rag_precision_at_k": round(rag_precision, 4),
            "rag_hits_count": n_hits,
            "seed": SEED,
            "timestamp": datetime.now().isoformat(),
        },
        "results": results_list,
    }

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"test_{domain}_rag_{timestamp}.json")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=4)

    print(f"\n[OK] Wyniki RAG zapisano w: {output_file}")
    print(f"   Następny krok: python analytics/evaluate_with_scale_openai.py --domain {domain}")


if __name__ == "__main__":
    main()
