# -*- coding: utf-8 -*-
"""
Przebudowa indeksów FAISS dla wszystkich domen RAG.

Zmiany względem RAG/ (stary index):
  - Model embeddingów: intfloat/multilingual-e5-large (1024d, SOTA dla j. polskiego)
    zamiast paraphrase-multilingual-MiniLM-L12-v2 (384d)
  - Typ indeksu: IndexFlatIP (inner product = cosine similarity po normalizacji)
    zamiast IndexFlatL2 (euclidean distance)
  - Chunki kopiowane bez zmian z RAG/ (źródło prawdy)
  - Weryfikacja po przebudowie: precision@5 na próbce datasetu

Uruchomienie:
  python RAG_NEW/build_index.py              # wszystkie domeny
  python RAG_NEW/build_index.py --domain uokik  # tylko jedna domena

Wymagania:
  pip install faiss-cpu sentence-transformers torch
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# -----------------------------------------------------------------------
# Konfiguracja domen
# -----------------------------------------------------------------------
BASE_NEW   = Path("d:/MGR_2026/RAG_NEW")

EMBED_MODEL = "intfloat/multilingual-e5-large"

DOMAINS = {
    "uokik": {
        "req_src":     Path("d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_uokik.json"),
        "chunks_dst":  BASE_NEW  / "uokik" / "preprocessing_doc_chunks.json",
        "index_dst":   BASE_NEW  / "uokik" / "preprocessing_faiss_index.bin",
        "dataset":     Path("d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_uokik_with_ctx.jsonl"),
        "verify_k":    5,
        "verify_n":    50,
    },
    "opieka": {
        "req_src":     Path("d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_opieka.json"),
        "chunks_dst":  BASE_NEW  / "opieka" / "preprocessing_doc_chunks.json",
        "index_dst":   BASE_NEW  / "opieka" / "preprocessing_faiss_index.bin",
        "dataset":     Path("d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_opieka_with_ctx.jsonl"),
        "verify_k":    5,
        "verify_n":    50,
    },
    "opieka_v2": {
        "req_src":     Path("d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_req_opieka_v2.json" if not Path("d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_opieka_v2.json").exists() else "d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_opieka_v2.json"),
        "chunks_dst":  BASE_NEW  / "opieka_v2" / "preprocessing_doc_chunks.json",
        "index_dst":   BASE_NEW  / "opieka_v2" / "preprocessing_faiss_index.bin",
        "dataset":     Path("d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_opieka_v2_with_ctx.jsonl"),
        "verify_k":    5,
        "verify_n":    50,
    },
    "rynek": {
        "req_src":     Path("d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_rynek.json"),
        "chunks_dst":  BASE_NEW  / "rynek" / "preprocessing_doc_chunks.json",
        "index_dst":   BASE_NEW  / "rynek" / "preprocessing_faiss_index.bin",
        "dataset":     Path("d:/MGR_2026/x_Dastaset_pipeline/4.dataset/output/jsonl_with_context/dataset_rynek_with_ctx.jsonl"),
        "verify_k":    5,
        "verify_n":    50,
    },
}


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------
def generate_chunks_from_req(path: Path) -> list[str]:
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        for item in data:
            historyjka = item.get("historia_uzytkownika", "").strip()
            kryteria = item.get("kryteria_akceptacji", [])
            
            # Wdrożenie Story-level Grouping (łączenie wszystkich kryteriów danej historyjki)
            parts = []
            if historyjka:
                parts.append(f"Historyjka użytkownika: {historyjka}")
            
            if kryteria:
                valid_kryteria = [k.strip() for k in kryteria if k.strip()]
                if valid_kryteria:
                    parts.append("Kryteria akceptacji:\n" + "\n".join([f"- {k}" for k in valid_kryteria]))
            
            if parts:
                chunks.append("\n".join(parts))
    return chunks


def load_dataset_sample(path: Path, n: int, seed: int = 42) -> list[dict]:
    if not path.exists():
        print(f"      [WARN] Dataset nie znaleziony: {path} — pomijam weryfikacje.")
        return []
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data), size=min(n, len(data)), replace=False)
    return [data[i] for i in idx]


def extract_question(user_content: str) -> str:
    import re
    m = re.search(r"Pytanie:\s*(.+)$", user_content, re.DOTALL)
    return m.group(1).strip() if m else user_content.strip()


def extract_expected_context(user_content: str) -> str:
    import re
    m = re.search(r"Kontekst:\n(.+?)\n\nPytanie:", user_content, re.DOTALL)
    return m.group(1).strip() if m else ""


def encode_chunks(model, chunks: list[str], batch_size: int = 64) -> np.ndarray:
    """Enkoduje chunki z prefixem 'passage:' wymaganym przez E5."""
    prefixed = [f"passage: {c}" for c in chunks]
    total = len(prefixed)
    all_embs = []
    for i in range(0, total, batch_size):
        batch = prefixed[i:i + batch_size]
        embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        all_embs.append(embs)
        print(f"      Enkodowanie chunków: {min(i + batch_size, total)}/{total}", end="\r")
    print()
    return np.vstack(all_embs).astype(np.float32)


def build_faiss_index(embeddings: np.ndarray):
    """Buduje IndexFlatIP (cosine similarity po normalizacji L2)."""
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def verify_precision(model, index, chunks: list[str], samples: list[dict], top_k: int) -> float:
    """Oblicza Precision@k: ile pytań z datasetu RAG trafia w oczekiwany chunk."""
    import re
    hits = 0
    total = 0

    for sample in samples:
        messages = sample.get("messages", [])
        user_content = next((m["content"] for m in messages if m["role"] == "user"), "")
        if not user_content:
            continue

        question    = extract_question(user_content)
        expected    = extract_expected_context(user_content)
        if not expected:
            continue

        # E5 wymaga prefixu 'query:' dla zapytań
        q_emb = model.encode([f"query: {question}"], normalize_embeddings=True).astype(np.float32)
        distances, indices = index.search(q_emb, top_k)

        expected_prefix = expected[:120].strip()
        hit = False
        for idx in indices[0]:
            if idx != -1 and idx < len(chunks):
                if expected_prefix in chunks[idx] or chunks[idx][:120] in expected:
                    hit = True
                    break

        if hit:
            hits += 1
        total += 1

    return hits / total if total else 0.0


# -----------------------------------------------------------------------
# Główna logika
# -----------------------------------------------------------------------
def build_domain(domain: str, cfg: dict, model) -> dict:
    import faiss

    print(f"\n{'='*55}")
    print(f"  Domena: {domain.upper()}")
    print(f"{'='*55}")

    # 1. Wygeneruj chunki z oryginalnego json
    print(f"  [1] Generowanie chunków z: {cfg['req_src']}")
    chunks = generate_chunks_from_req(cfg["req_src"])
    print(f"      Liczba chunków: {len(chunks)}")

    # 2. Zapisz chunki do RAG_NEW
    cfg["chunks_dst"].parent.mkdir(parents=True, exist_ok=True)
    with open(cfg["chunks_dst"], "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=4)
    print(f"  [2] Chunki zapisane -> {cfg['chunks_dst']}")

    # 3. Enkoduj chunki
    print(f"  [3] Enkodowanie chunków modelem: {EMBED_MODEL}")
    t0 = time.time()
    embeddings = encode_chunks(model, chunks)
    elapsed = time.time() - t0
    print(f"      Gotowe! Ksztalt: {embeddings.shape}  (czas: {elapsed:.1f}s)")

    # 4. Zbuduj index FAISS
    print(f"  [4] Budowanie indeksu FAISS (IndexFlatIP)...")
    index = build_faiss_index(embeddings)
    print(f"      Wektory w indeksie: {index.ntotal}, wymiar: {index.d}")

    # 5. Zapisz index
    faiss.write_index(index, str(cfg["index_dst"]))
    size_mb = cfg["index_dst"].stat().st_size / 1024 / 1024
    print(f"  [5] Indeks zapisany -> {cfg['index_dst']}  ({size_mb:.2f} MB)")

    # 6. Weryfikacja precision (porownanie ze starym indexem)
    result = {"domain": domain, "chunks": len(chunks), "dim": index.d}

    samples = load_dataset_sample(cfg["dataset"], cfg["verify_n"])
    if samples:
        print(f"  [6] Weryfikacja Precision@{cfg['verify_k']} na {len(samples)} próbkach...")
        precision = verify_precision(model, index, chunks, samples, cfg["verify_k"])
        result["precision_at_k"] = round(precision, 4)
        result["top_k"] = cfg["verify_k"]
        status = "[OK]" if precision >= 0.85 else ("[!!]" if precision >= 0.65 else "[ERR]")
        print(f"      {status} Precision@{cfg['verify_k']} = {precision:.2%}  ({round(precision * len(samples))}/{len(samples)})")
    else:
        result["precision_at_k"] = None
        result["top_k"] = cfg["verify_k"]

    return result


def main():
    parser = argparse.ArgumentParser(description="Przebudowa indeksow FAISS z intfloat/multilingual-e5-large")
    parser.add_argument("--domain", choices=list(DOMAINS.keys()), default=None,
                        help="Buduj tylko wskazana domene (domyslnie: wszystkie)")
    args = parser.parse_args()

    domains_to_build = {args.domain: DOMAINS[args.domain]} if args.domain else DOMAINS

    print(f"Model embeddingów: {EMBED_MODEL}")
    print("Ladowanie modelu (moze chwile potrwac)...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)
    print(f"Wymiar embeddingów: {model.get_sentence_embedding_dimension()}d")

    report = []
    for domain, cfg in domains_to_build.items():
        try:
            result = build_domain(domain, cfg, model)
            report.append(result)
        except Exception as e:
            print(f"\n[ERR] Blad dla domeny {domain}: {e}")
            import traceback
            traceback.print_exc()

    # Podsumowanie
    print(f"\n{'='*55}")
    print("  PODSUMOWANIE")
    print(f"{'='*55}")
    for r in report:
        prec = f"{r['precision_at_k']:.2%}" if r["precision_at_k"] is not None else "N/A"
        print(f"  {r['domain']:8s}  chunks={r['chunks']:4d}  dim={r['dim']}d  "
              f"Precision@{r['top_k']}={prec}")

    # Zapis raportu JSON
    report_path = BASE_NEW / "build_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"model": EMBED_MODEL, "index_type": "IndexFlatIP", "domains": report}, f,
                  ensure_ascii=False, indent=2)
    print(f"\nRaport zapisany: {report_path}")


if __name__ == "__main__":
    main()
