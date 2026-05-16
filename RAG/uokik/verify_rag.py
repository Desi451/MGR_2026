# -*- coding: utf-8 -*-
"""
Skrypt weryfikacji konfiguracji RAG (uokik).

Sprawdza:
  1. Integralność FAISS index (wymiar, liczba wektorów)
  2. Diagnostykę chunków (długości, duplikaty, pokrycie datasetu)
  3. Trafność RAG: dla próbki pytań z datasetu sprawdza czy RAG zwraca
     właściwy chunk (ten, który był kontekstem w datasecie)
  4. Przykładowe wyniki wyszukiwania (top-5) dla wybranych pytań

Uruchomienie:
  python RAG/uokik/verify_rag.py
"""

import json
import re
import numpy as np
import os
import sys
from collections import Counter

# --- Konfiguracja ---
FAISS_INDEX_PATH  = "d:/MGR_2026/RAG/uokik/preprocessing_faiss_index.bin"
DOC_CHUNKS_PATH   = "d:/MGR_2026/RAG/uokik/preprocessing_doc_chunks.json"
DATASET_PATH      = "d:/MGR_2026/req_pipe_fixed/jsonl_optimized/dataset_uokik_optimized.jsonl"
EMBED_MODEL_NAME  = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K             = 5
VERIFY_SAMPLES    = 50   # ile próbek z datasetu weryfikujemy
SEED              = 42


def load_chunks(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(path: str) -> list[dict]:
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
    """Sprawdza czy expected_context pokrywa się z którymś z hitów (prefix match)."""
    if not expected_context:
        return False, None
    prefix = expected_context[:120].strip()
    for hit in hits:
        chunk = hit["chunk_text"]
        if prefix in chunk or chunk[:120] in expected_context:
            return True, hit["rank"]
    return False, None


def main():
    print("=" * 60)
    print("WERYFIKACJA KONFIGURACJI RAG — UOKiK")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. Ładowanie chunków
    # ----------------------------------------------------------------
    print("\n[1] Wczytywanie chunków...")
    chunks = load_chunks(DOC_CHUNKS_PATH)
    print(f"    Liczba chunków: {len(chunks)}")

    lengths = [len(c) for c in chunks]
    print(f"    Długość chunka — min: {min(lengths)}, max: {max(lengths)}, "
          f"avg: {np.mean(lengths):.0f}, median: {int(np.median(lengths))}")

    # Duplikaty
    unique = set(chunks)
    n_dupes = len(chunks) - len(unique)
    print(f"    Duplikaty: {n_dupes}")
    if n_dupes > 0:
        print("    [!!]  UWAGA: znaleziono duplikaty — mogą fałszować wyniki RAG!")

    # Puste
    empty = sum(1 for c in chunks if not c.strip())
    print(f"    Puste chunki: {empty}")

    # ----------------------------------------------------------------
    # 2. FAISS index
    # ----------------------------------------------------------------
    print("\n[2] Wczytywanie indeksu FAISS...")
    try:
        import faiss
    except ImportError:
        print("    [ERR] Brak pakietu faiss — zainstaluj: pip install faiss-cpu")
        sys.exit(1)

    index = faiss.read_index(FAISS_INDEX_PATH)
    print(f"    Typ indeksu:  {type(index).__name__}")
    print(f"    Wymiar:       {index.d}")
    print(f"    # wektorów:   {index.ntotal}")

    if index.ntotal != len(chunks):
        print(f"    [!!]  NIEZGODNOŚĆ: {index.ntotal} wektorów w FAISS vs {len(chunks)} chunków!")
    else:
        print(f"    [OK] Liczba wektorów zgadza się z liczbą chunków.")

    # ----------------------------------------------------------------
    # 3. Model embeddingów
    # ----------------------------------------------------------------
    print(f"\n[3] Ładowanie modelu embeddingów: {EMBED_MODEL_NAME}...")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("    [ERR] Brak pakietu sentence-transformers")
        sys.exit(1)

    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    dim = embed_model.get_sentence_embedding_dimension()
    print(f"    Wymiar embeddingów modelu: {dim}")

    if dim != index.d:
        print(f"    [ERR] NIEZGODNOŚĆ WYMIARÓW: model={dim}, FAISS index={index.d}")
        print("       RAG nie będzie działać poprawnie! Przebuduj index.")
    else:
        print(f"    [OK] Wymiar embeddingów zgodny z FAISS index ({dim}d).")

    # ----------------------------------------------------------------
    # 4. Weryfikacja trafności RAG na próbce datasetu
    # ----------------------------------------------------------------
    print(f"\n[4] Weryfikacja trafności RAG na {VERIFY_SAMPLES} próbkach z datasetu...")
    dataset = load_dataset(DATASET_PATH)
    print(f"    Łącznie próbek w datasecie: {len(dataset)}")

    # Losowa próbka (deterministyczna)
    rng = np.random.default_rng(SEED)
    idx_sample = rng.choice(len(dataset), size=min(VERIFY_SAMPLES, len(dataset)), replace=False)
    samples = [dataset[i] for i in idx_sample]

    hits_total = 0
    miss_examples = []
    rank_distribution = Counter()

    for sample in samples:
        messages = sample.get("messages", [])
        user_content = next((m["content"] for m in messages if m["role"] == "user"), "")
        if not user_content:
            continue

        question = extract_raw_question(user_content)
        expected_ctx = extract_expected_context(user_content)

        # Wyszukaj w FAISS
        q_emb = embed_model.encode([question], normalize_embeddings=True).astype(np.float32)
        distances, indices = index.search(q_emb, TOP_K)

        hits = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx != -1 and idx < len(chunks):
                hits.append({
                    "rank": rank + 1,
                    "chunk_idx": int(idx),
                    "distance": float(dist),
                    "chunk_text": chunks[idx],
                })

        hit, best_rank = is_context_hit(expected_ctx, hits)
        if hit:
            hits_total += 1
            rank_distribution[best_rank] += 1
        else:
            miss_examples.append({
                "question": question[:120],
                "expected_prefix": expected_ctx[:120],
                "top1_chunk_prefix": hits[0]["chunk_text"][:120] if hits else "",
            })

    n_tested = len(samples)
    precision = hits_total / n_tested if n_tested else 0.0

    print(f"\n    --- Wyniki trafności RAG ---")
    print(f"    Zbadano próbek:     {n_tested}")
    print(f"    Trafienia (hit):    {hits_total}")
    print(f"    Chybienia (miss):   {n_tested - hits_total}")
    print(f"    Precision@{TOP_K}:    {precision:.4f}  ({hits_total}/{n_tested})")
    print(f"    Rozkład rang trafień: {dict(rank_distribution)}")

    if precision >= 0.85:
        print(f"\n    [OK] RAG dobrze skonfigurowany! Precision@{TOP_K} = {precision:.2%}")
    elif precision >= 0.65:
        print(f"\n    [!!]  RAG działa częściowo. Precision@{TOP_K} = {precision:.2%} — "
              "rozważ przebudowę indeksu lub lepszy model embeddingów.")
    else:
        print(f"\n    [ERR] RAG ma niską precyzję! Precision@{TOP_K} = {precision:.2%} — "
              "konieczna weryfikacja chunków i indeksu.")

    # Przykłady chybień
    if miss_examples:
        print(f"\n    Przykłady chybień (pierwsze 3):")
        for ex in miss_examples[:3]:
            print(f"      Pytanie:          {ex['question']}")
            print(f"      Oczekiwany ctx:   {ex['expected_prefix']}")
            print(f"      Pobrany top-1:    {ex['top1_chunk_prefix']}")
            print()

    # ----------------------------------------------------------------
    # 5. Przykładowe wyszukiwania interaktywne
    # ----------------------------------------------------------------
    print("\n[5] Przykładowe zapytania testowe:")
    test_queries = [
        "Jakie warunki muszą być spełnione, aby system był utrzymywany przez 12 miesięcy?",
        "Co się stanie, gdy użytkownik aktywuje dwuetapową weryfikację tożsamości?",
        "W jakim celu administrator zarządza repozytorium plików?",
    ]
    for q in test_queries:
        print(f"\n  Zapytanie: {q}")
        q_emb = embed_model.encode([q], normalize_embeddings=True).astype(np.float32)
        distances, indices = index.search(q_emb, 3)
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx != -1 and idx < len(chunks):
                chunk_preview = chunks[idx].replace("\n", " ")[:120]
                print(f"    #{rank+1} [idx={idx}, dist={dist:.4f}]: {chunk_preview}...")

    print("\n" + "=" * 60)
    print("WERYFIKACJA ZAKOŃCZONA")
    print("=" * 60)


if __name__ == "__main__":
    main()

