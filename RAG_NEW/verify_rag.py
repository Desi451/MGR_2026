# -*- coding: utf-8 -*-
"""
Weryfikacja konfiguracji RAG_NEW (uokik) — nowy model e5-large, IndexFlatIP.

Uruchomienie:
  python RAG_NEW/verify_rag.py
  python RAG_NEW/verify_rag.py --domain opieka
"""

import argparse
import json
import re
import numpy as np
import os
import sys
from collections import Counter
from pathlib import Path

# --- Konfiguracja ---
BASE_NEW         = Path("d:/MGR_2026/RAG_NEW")
EMBED_MODEL_NAME = "intfloat/multilingual-e5-large"
TOP_K            = 5
VERIFY_SAMPLES   = 100
SEED             = 42

DOMAIN_CONFIGS = {
    "uokik": {
        "chunks":   BASE_NEW / "uokik" / "preprocessing_doc_chunks.json",
        "index":    BASE_NEW / "uokik" / "preprocessing_faiss_index.bin",
        "dataset":  Path("d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_uokik_with_ctx.jsonl"),
    },
    "opieka": {
        "chunks":   BASE_NEW / "opieka" / "preprocessing_doc_chunks.json",
        "index":    BASE_NEW / "opieka" / "preprocessing_faiss_index.bin",
        "dataset":  Path("d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_opieka_with_ctx.jsonl"),
    },
    "rynek": {
        "chunks":   BASE_NEW / "rynek" / "preprocessing_doc_chunks.json",
        "index":    BASE_NEW / "rynek" / "preprocessing_faiss_index.bin",
        "dataset":  Path("d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_rynek_with_ctx.jsonl"),
    },
}


def load_chunks(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(path: Path) -> list[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_raw_question(user_content: str) -> str:
    m = re.search(r"Pytanie:\s*(.+)$", user_content, re.DOTALL)
    return m.group(1).strip() if m else user_content.strip()


def extract_expected_context(user_content: str) -> str:
    m = re.search(r"Kontekst:\n(.+?)\n\nPytanie:", user_content, re.DOTALL)
    return m.group(1).strip() if m else ""


def is_context_hit(expected_context: str, hits: list) -> tuple[bool, int | None]:
    if not expected_context:
        return False, None
    prefix = expected_context[:120].strip()
    for hit in hits:
        chunk = hit["chunk_text"]
        if prefix in chunk or chunk[:120] in expected_context:
            return True, hit["rank"]
    return False, None


def verify_domain(domain: str, cfg: dict, embed_model, top_k: int, n_samples: int):
    import faiss

    print(f"\n{'='*60}")
    print(f"  DOMENA: {domain.upper()}")
    print(f"{'='*60}")

    # 1. Chunki
    print(f"\n[1] Chunki: {cfg['chunks']}")
    chunks = load_chunks(cfg["chunks"])
    lengths = [len(c) for c in chunks]
    print(f"    Liczba:   {len(chunks)}")
    print(f"    Dlugosc:  min={min(lengths)}, max={max(lengths)}, avg={np.mean(lengths):.0f}")
    dupes = len(chunks) - len(set(chunks))
    print(f"    Duplikaty: {dupes}" + ("  [!!]" if dupes else "  [OK]"))

    # 2. FAISS
    print(f"\n[2] Indeks FAISS: {cfg['index']}")
    index = faiss.read_index(str(cfg["index"]))
    print(f"    Typ:      {type(index).__name__}")
    print(f"    Wymiar:   {index.d}")
    print(f"    Wektory:  {index.ntotal}")
    match_str = "[OK]" if index.ntotal == len(chunks) else "[ERR] NIEZGODNOSC!"
    print(f"    Zgodnosc z chunkami: {match_str}")

    dim_model = embed_model.get_sentence_embedding_dimension()
    dim_match = "[OK]" if dim_model == index.d else f"[ERR] model={dim_model} vs index={index.d}"
    print(f"    Wymiar modelu vs indeksu: {dim_match}")

    # 3. Precision@k
    print(f"\n[3] Weryfikacja Precision@{top_k} na {n_samples} probkach...")
    if not cfg["dataset"].exists():
        print(f"    [WARN] Dataset nie znaleziony: {cfg['dataset']} — pomijam.")
        return

    dataset = load_dataset(cfg["dataset"])
    rng = np.random.default_rng(SEED)
    idx_sample = rng.choice(len(dataset), size=min(n_samples, len(dataset)), replace=False)
    samples = [dataset[i] for i in idx_sample]

    hits_total = 0
    rank_dist = Counter()
    miss_examples = []

    for sample in samples:
        messages = sample.get("messages", [])
        user_content = next((m["content"] for m in messages if m["role"] == "user"), "")
        if not user_content:
            continue

        question     = extract_raw_question(user_content)
        expected_ctx = extract_expected_context(user_content)

        # E5 wymaga prefixu 'query:' dla zapytan
        q_emb = embed_model.encode(
            [f"query: {question}"], normalize_embeddings=True
        ).astype(np.float32)
        distances, indices = index.search(q_emb, top_k)

        hits_list = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx != -1 and idx < len(chunks):
                hits_list.append({"rank": rank + 1, "chunk_idx": int(idx),
                                  "distance": float(dist), "chunk_text": chunks[idx]})

        hit, best_rank = is_context_hit(expected_ctx, hits_list)
        if hit:
            hits_total += 1
            rank_dist[best_rank] += 1
        else:
            miss_examples.append({
                "question":         question[:120],
                "expected_prefix":  expected_ctx[:120],
                "top1_chunk":       hits_list[0]["chunk_text"][:120] if hits_list else "",
            })

    n_tested  = len(samples)
    precision = hits_total / n_tested if n_tested else 0.0

    print(f"\n    Zbadano:          {n_tested}")
    print(f"    Trafienia (hit):  {hits_total}")
    print(f"    Chybienia (miss): {n_tested - hits_total}")
    print(f"    Precision@{top_k}:   {precision:.4f}  ({hits_total}/{n_tested})")
    print(f"    Rozklad rang:     {dict(rank_dist)}")

    if precision >= 0.85:
        print(f"\n    [OK] RAG dobrze skonfigurowany! Precision@{top_k} = {precision:.2%}")
    elif precision >= 0.65:
        print(f"\n    [!!] RAG dziala czesciowo. Precision@{top_k} = {precision:.2%}")
    else:
        print(f"\n    [ERR] RAG ma niska precyzje! Precision@{top_k} = {precision:.2%}")

    if miss_examples:
        print(f"\n    Przyklady chybien (pierwsze 3):")
        for ex in miss_examples[:3]:
            print(f"      Pytanie:        {ex['question']}")
            print(f"      Oczekiwany ctx: {ex['expected_prefix']}")
            print(f"      Pobrany top-1:  {ex['top1_chunk']}")
            print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=list(DOMAIN_CONFIGS.keys()), default=None)
    args = parser.parse_args()

    domains = {args.domain: DOMAIN_CONFIGS[args.domain]} if args.domain else DOMAIN_CONFIGS

    print("=" * 60)
    print("WERYFIKACJA RAG_NEW")
    print(f"Model: {EMBED_MODEL_NAME}")
    print("=" * 60)

    print(f"\nLadowanie modelu embeddingów: {EMBED_MODEL_NAME}...")
    from sentence_transformers import SentenceTransformer
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    print(f"Wymiar: {embed_model.get_sentence_embedding_dimension()}d")

    for domain, cfg in domains.items():
        verify_domain(domain, cfg, embed_model, TOP_K, VERIFY_SAMPLES)

    print(f"\n{'='*60}")
    print("WERYFIKACJA ZAKONCZONA")
    print("=" * 60)


if __name__ == "__main__":
    main()
