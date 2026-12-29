import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_NEW     = PROJECT_ROOT / "RAG_NEW"
REQ_DIR      = PROJECT_ROOT / "Dastaset_pipeline" / "2.requirements" / "output"
DATASET_DIR  = PROJECT_ROOT / "Dastaset_pipeline" / "4.dataset" / "output" / "splits" / "val"

EMBED_MODEL = "intfloat/multilingual-e5-large"

DOMAINS = {
    "uokik": {
        "req_src":     REQ_DIR / "req_uokik.json",
        "chunks_dst":  BASE_NEW / "uokik" / "preprocessing_doc_chunks.json",
        "index_dst":   BASE_NEW / "uokik" / "preprocessing_faiss_index.bin",
        "dataset":     DATASET_DIR / "dataset_uokik_with_ctx.jsonl",
        "verify_k":    5,
        "verify_n":    50,
    },
    "opieka_v2": {
        "req_src":     REQ_DIR / "req_opieka_v2.json",
        "chunks_dst":  BASE_NEW / "opieka_v2" / "preprocessing_doc_chunks.json",
        "index_dst":   BASE_NEW / "opieka_v2" / "preprocessing_faiss_index.bin",
        "dataset":     DATASET_DIR / "dataset_opieka_v2_with_ctx.jsonl",
        "verify_k":    5,
        "verify_n":    50,
    },
    "rynek": {
        "req_src":     REQ_DIR / "req_rynek.json",
        "chunks_dst":  BASE_NEW / "rynek" / "preprocessing_doc_chunks.json",
        "index_dst":   BASE_NEW / "rynek" / "preprocessing_faiss_index.bin",
        "dataset":     DATASET_DIR / "dataset_rynek_with_ctx.jsonl",
        "verify_k":    5,
        "verify_n":    50,
    },
}


def generate_chunks_from_req(path: Path) -> list[str]:
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        for item in data:
            historyjka = item.get("historia_uzytkownika", "").strip()
            kryteria = item.get("kryteria_akceptacji", [])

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
        return []
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    data = [r for r in data if r["rodzaj"] != "zly_kontekst"]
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
    prefixed = [f"passage: {c}" for c in chunks]
    total = len(prefixed)
    all_embs = []
    for i in range(0, total, batch_size):
        batch = prefixed[i:i + batch_size]
        embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        all_embs.append(embs)
    return np.vstack(all_embs).astype(np.float32)


def build_faiss_index(embeddings: np.ndarray):
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def verify_hit_rate(model, index, chunks: list[str], samples: list[dict], top_k: int) -> float:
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

        q_emb = model.encode([f"query: {question}"], normalize_embeddings=True).astype(np.float32)
        distances, indices = index.search(q_emb, top_k)

        if any(chunks[idx] == expected for idx in indices[0] if 0 <= idx < len(chunks)):
            hits += 1
        total += 1

    return hits / total if total else 0.0

def build_domain(domain: str, cfg: dict, model) -> dict:
    import faiss

    chunks = generate_chunks_from_req(cfg["req_src"])

    cfg["chunks_dst"].parent.mkdir(parents=True, exist_ok=True)
    embeddings = encode_chunks(model, chunks)

    index = build_faiss_index(embeddings)

    chunks_tmp = cfg["chunks_dst"].with_suffix(".json.tmp")
    index_tmp = cfg["index_dst"].with_suffix(".bin.tmp")
    with open(chunks_tmp, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=4)
    faiss.write_index(index, str(index_tmp))
    os.replace(chunks_tmp, cfg["chunks_dst"])
    os.replace(index_tmp, cfg["index_dst"])

    result = {"domain": domain, "chunks": len(chunks), "dim": index.d}

    samples = load_dataset_sample(cfg["dataset"], cfg["verify_n"])
    if samples:
        hit_rate = verify_hit_rate(model, index, chunks, samples, cfg["verify_k"])
        result["hit_rate_at_k"] = round(hit_rate, 4)
        result["top_k"] = cfg["verify_k"]
    else:
        result["hit_rate_at_k"] = None
        result["top_k"] = cfg["verify_k"]

    return result


def load_report_entries(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        report = json.load(f)
    if report.get("model") != EMBED_MODEL:
        return {}
    return {entry["domain"]: entry for entry in report["domains"] if entry["domain"] in DOMAINS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=list(DOMAINS.keys()), default=None)
    args = parser.parse_args()

    domains_to_build = {args.domain: DOMAINS[args.domain]} if args.domain else DOMAINS

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL)

    report_path = BASE_NEW / "build_report.json"
    report = load_report_entries(report_path)
    failed = []
    for domain, cfg in domains_to_build.items():
        try:
            report[domain] = build_domain(domain, cfg, model)
        except Exception:
            import traceback
            traceback.print_exc()
            failed.append(domain)

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"model": EMBED_MODEL, "index_type": "IndexFlatIP", "domains": list(report.values())}, f,
                  ensure_ascii=False, indent=2)

    if failed:
        sys.exit(f"Nieudane domeny: {', '.join(failed)}")


if __name__ == "__main__":
    main()
