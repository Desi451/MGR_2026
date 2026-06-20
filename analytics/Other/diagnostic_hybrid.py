# -*- coding: utf-8 -*-
"""
Skrypt diagnostyczny do analizy i symulacji wyszukiwania hybrydowego:
  FAISS (Dense Semantic) + BM25 (Sparse Lexical) z fuzją rankingów RRF (Reciprocal Rank Fusion).
Wczytuje pytania testowe i sprawdza, czy Recall@5 rośnie w porównaniu do samego FAISS.
"""

import json
import os
import re
import math
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# --- POLSKIE STOP WORDS DO OPTYMALIZACJI BM25 ---
POLISH_STOP_WORDS = {
    "i", "w", "na", "z", "do", "o", "że", "się", "jest", "a", "po", "za", "jak", "to", "dla",
    "wraz", "oraz", "lub", "czy", "ale", "bo", "gdy", "tu", "tam", "tylko", "te", "ta", "to",
    "ten", "tych", "tym", "tej", "taki", "takie", "takich", "przez", "przy", "pod", "nad",
    "przed", "czyli", "jego", "jej", "ich", "go", "ci", "mu", "im", "we", "ze", "od", "do"
}

def clean_and_tokenize(text: str) -> list:
    """Oczyszcza tekst i dzieli na tokeny (lowercase, bez interpunkcji, usuwanie stop words)."""
    text = text.lower()
    # Usuń znaki interpunkcyjne
    text = re.sub(r'[^\w\s\-_]', ' ', text)
    tokens = text.split()
    # Filtruj stop words i krótkie tokeny
    return [t for t in tokens if t not in POLISH_STOP_WORDS and len(t) > 1]


class BM25:
    """Niezależna i zoptymalizowana implementacja BM25 dla języka polskiego."""
    def __init__(self, corpus: list, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.avg_doc_len = 0.0
        
        self.doc_lengths = []
        self.doc_token_counts = [] # lista słowników term_freq dla każdego dokumentu
        self.doc_freqs = {} # term -> liczba dokumentów zawierających term
        
        # Tokenizacja i zliczanie
        total_len = 0
        for doc in corpus:
            tokens = clean_and_tokenize(doc)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_len += doc_len
            
            # Częstość słów w dokumencie
            term_freqs = {}
            for token in tokens:
                term_freqs[token] = term_freqs.get(token, 0) + 1
                
            self.doc_token_counts.append(term_freqs)
            
            # Częstość dokumentów (doc frequency)
            for token in term_freqs.keys():
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
                
        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 0.0
        
        # Obliczenie IDF dla wszystkich słów
        self.idfs = {}
        for term, df in self.doc_freqs.items():
            # Standardowy wzór IDF z wygładzeniem
            self.idfs[term] = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)

    def get_scores(self, query: str) -> np.ndarray:
        """Oblicza wyniki BM25 dla zapytania dla wszystkich dokumentów w korpusie."""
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
                
                # Wzór BM25 na dopasowanie słowa w dokumencie
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[doc_idx] += idf * (numerator / denominator)
                
        return scores

    def search(self, query: str, top_k: int = 10) -> list:
        """Wyszukuje top_k dokumentów dla zapytania."""
        scores = self.get_scores(query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(idx, float(scores[idx])) for idx in top_indices if scores[idx] > 0]


class HybridRetriever:
    """Retriever łączący wyszukiwanie semantyczne (FAISS) i leksykalne (BM25) za pomocą RRF."""
    def __init__(self, index_path: str, chunks_path: str, device: str = "cpu"):
        print("Inicjalizacja HybridRetrievera...")
        self.embedding_model = SentenceTransformer(
            "intfloat/multilingual-e5-large",
            device=device,
        )
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.doc_chunks = json.load(f)
            
        print(f"Załadowano {len(self.doc_chunks)} chunków do BM25 i FAISS.")
        self.bm25 = BM25(self.doc_chunks)
        print("Inicjalizacja BM25 zakończona pomyślnie.")

    def retrieve_hybrid(self, query: str, top_k: int = 5, faiss_retrieve_k: int = 20, bm25_retrieve_k: int = 20, rrf_k: int = 60) -> list:
        """
        Pobiera dokumenty hybrydowo:
        1. Wyszukuje w FAISS (Top-20)
        2. Wyszukuje w BM25 (Top-20)
        3. Łączy za pomocą Reciprocal Rank Fusion (RRF)
        4. Zwraca Top-K
        """
        # 1. FAISS Search
        q_text = f"query: {query}"
        query_embedding = self.embedding_model.encode([q_text], normalize_embeddings=True).astype(np.float32)
        faiss_distances, faiss_indices = self.index.search(query_embedding, faiss_retrieve_k)
        
        faiss_ranking = []
        for rank, (idx, dist) in enumerate(zip(faiss_indices[0], faiss_distances[0])):
            if idx != -1 and idx < len(self.doc_chunks):
                faiss_ranking.append(int(idx))
                
        # 2. BM25 Search
        bm25_results = self.bm25.search(query, top_k=bm25_retrieve_k)
        bm25_ranking = [idx for idx, score in bm25_results]
        
        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        
        # Punktacja z rankingu FAISS
        for rank_idx, doc_idx in enumerate(faiss_ranking):
            rank = rank_idx + 1 # 1-indexed
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))
            
        # Punktacja z rankingu BM25
        for rank_idx, doc_idx in enumerate(bm25_ranking):
            rank = rank_idx + 1 # 1-indexed
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))
            
        # 4. Sortowanie po RRF Score
        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Przygotowanie ostatecznych hitów
        final_hits = []
        for rank_idx, (doc_idx, score) in enumerate(sorted_rrf[:top_k]):
            # Ustalmy pozycję w oryginalnym FAISS, jeśli tam był (potrzebne do diagnostyki rerankera)
            original_faiss_rank = None
            if doc_idx in faiss_ranking:
                original_faiss_rank = faiss_ranking.index(doc_idx) + 1
                
            final_hits.append({
                "rank": rank_idx + 1,
                "chunk_idx": doc_idx,
                "chunk_text": self.doc_chunks[doc_idx],
                "rrf_score": round(float(score), 6),
                "original_faiss_rank": original_faiss_rank,
                "in_faiss": doc_idx in faiss_ranking,
                "in_bm25": doc_idx in bm25_ranking
            })
            
        return final_hits


def check_match(expected_prefix: str, chunk_text: str) -> bool:
    if not expected_prefix:
        return False
    return expected_prefix in chunk_text or chunk_text[:120] in expected_prefix


def main():
    import sys
    sys.path.append("d:/MGR_2026/model_training/eurollm_new")
    DOMAIN = "uokik"
    DATASET_PATH = f"d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_{DOMAIN}_with_ctx.jsonl"
    FAISS_INDEX_PATH = f"d:/MGR_2026/RAG_NEW/{DOMAIN}/preprocessing_faiss_index.bin"
    DOC_CHUNKS_PATH  = f"d:/MGR_2026/RAG_NEW/{DOMAIN}/preprocessing_doc_chunks.json"
    
    print("=== ROZPOCZYNAM TEST DIAGNOSTYCZNY HYBRID SEARCH (FAISS + BM25) ===")
    print(f"Ścieżka FAISS:  {FAISS_INDEX_PATH}")
    print(f"Ścieżka Chunks: {DOC_CHUNKS_PATH}")
    
    # Inicjalizacja retrievera hybrydowego
    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") or True else "cpu"
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Urządzenie: {device}")
    
    retriever = HybridRetriever(FAISS_INDEX_PATH, DOC_CHUNKS_PATH, device=device)
    
    # Wczytaj pytania testowe
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]
        
    # Losowanie tych samych 100 pytań (non-refusal) co w test_model_rag.py
    import random
    random.seed(42)
    
    # Filtrujemy non-refusal
    from test_model_rag import is_refusal
    answerable = []
    for item in samples:
        assistant_msgs = [m["content"] for m in item["messages"] if m["role"] == "assistant"]
        if assistant_msgs and not is_refusal(assistant_msgs[0]):
            answerable.append(item)
            
    test_samples = random.sample(answerable, min(100, len(answerable)))
    print(f"Załadowano {len(test_samples)} pytań testowych.")
    
    faiss_hits_count = 0
    hybrid_hits_count = 0
    
    saved_by_bm25 = [] # pytania uratowane przez BM25 (brak w FAISS Top-5, ale są w Hybrid Top-5)
    lost_by_hybrid = [] # pytania stracone w fuzji (były w FAISS Top-5, ale wypadły z Hybrid Top-5)
    
    from test_model_rag import extract_raw_question, extract_expected_context
    
    for i, sample in enumerate(test_samples, 1):
        user_content = next((m["content"] for m in sample["messages"] if m["role"] == "user"), "").strip()
        question = extract_raw_question(user_content)
        expected_context = extract_expected_context(user_content)
        expected_prefix = expected_context[:120].strip()
        
        # 1. Tradycyjne wyszukiwanie FAISS (Top-5)
        # Pobieramy z indexu za pomocą embeddingów
        q_text = f"query: {question}"
        import numpy as np
        query_embedding = retriever.embedding_model.encode([q_text], normalize_embeddings=True).astype(np.float32)
        distances, indices = retriever.index.search(query_embedding, 5)
        
        faiss_top_5 = []
        for idx in indices[0]:
            if idx != -1 and idx < len(retriever.doc_chunks):
                faiss_top_5.append(retriever.doc_chunks[idx])
                
        faiss_hit = any(check_match(expected_prefix, chunk) for chunk in faiss_top_5)
        if faiss_hit:
            faiss_hits_count += 1
            
        # 2. Nowe wyszukiwanie hybrydowe (Top-5)
        hybrid_hits = retriever.retrieve_hybrid(question, top_k=5)
        hybrid_hit = any(check_match(expected_prefix, hit["chunk_text"]) for hit in hybrid_hits)
        if hybrid_hit:
            hybrid_hits_count += 1
            
        # Szczegółowa analiza różnic
        if not faiss_hit and hybrid_hit:
            # BM25 uratował zapytanie!
            # Sprawdźmy które źródło dostarczyło poprawny dokument w hybrydzie
            matching_hit = next(hit for hit in hybrid_hits if check_match(expected_prefix, hit["chunk_text"]))
            saved_by_bm25.append({
                "id": i,
                "question": question,
                "in_faiss": matching_hit["in_faiss"],
                "in_bm25": matching_hit["in_bm25"],
                "rrf_rank": matching_hit["rank"]
            })
        elif faiss_hit and not hybrid_hit:
            # Hybryda zepsuła!
            lost_by_hybrid.append({
                "id": i,
                "question": question
            })
            
    print("\n==================================================")
    print("WYNIKI SYMULACJI HYBRID SEARCH (RECALL@5):")
    print("==================================================")
    print(f"Liczba pytań testowych:       {len(test_samples)}")
    print(f"FAISS Recall@5 (bazowy):      {faiss_hits_count / len(test_samples):.4f} ({faiss_hits_count}/{len(test_samples)})")
    print(f"Hybrid Recall@5 (hybrydowy):  {hybrid_hits_count / len(test_samples):.4f} ({hybrid_hits_count}/{len(test_samples)})")
    print(f"Różnica netto:                {hybrid_hits_count - faiss_hits_count:+d} pytań")
    print("--------------------------------------------------")
    
    print(f"Uratowane pytania przez BM25 (Recall@5 = False -> True): {len(saved_by_bm25)}")
    for x in saved_by_bm25:
        src = "BM25" if x["in_bm25"] and not x["in_faiss"] else "Oba"
        print(f"  - Q{x['id']}: '{x['question']}' (Źródło: {src}, Pozycja RRF: {x['rrf_rank']})")
        
    print(f"\nStracone pytania przez fuzję (Recall@5 = True -> False): {len(lost_by_hybrid)}")
    for x in lost_by_hybrid:
        print(f"  - Q{x['id']}: '{x['question']}'")
    print("==================================================")

if __name__ == "__main__":
    main()
