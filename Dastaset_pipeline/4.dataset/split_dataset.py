import json
import logging
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "RAG_NEW"))
from build_index import EMBED_MODEL, encode_chunks, generate_chunks_from_req

SPLITS_DIR = Path(__file__).resolve().parent / "output" / "splits"

SEED = 42
TEST_SHARE = 0.10
VAL_SHARE = 0.10
MIN_REFUSALS = 20
MIN_ANSWERABLE = 80

WRONG_CONTEXT_SHARE = 0.15
CANDIDATE_COUNT = 10
MAX_COVERAGE = 0.35

ANSWERABLE = "merytoryczne"
REFUSAL = "odmowa"
WRONG_CONTEXT = "zly_kontekst"

REFUSAL_ANSWER = "Dostarczone wymagania funkcjonalne nie precyzują tych informacji."
REFUSAL_SENTENCES = {
    REFUSAL_ANSWER,
    "Dostarczony dokument nie zawiera szczegółów technicznych ani implementacyjnych na ten temat.",
}

logger = logging.getLogger(__name__)


def normalize(text):
    return " ".join(text.split())


def load_sources(req_path):
    chunks = generate_chunks_from_req(req_path)
    with open(req_path, "r", encoding="utf-8") as f:
        requirements = json.load(f)
    if len(chunks) != len(requirements):
        raise ValueError(f"{req_path}: {len(requirements)} requirements but {len(chunks)} chunks")
    sources = {}
    for chunk, requirement in zip(chunks, requirements):
        sources.setdefault(normalize(chunk), requirement["kontekst_zrodlowy"])
    return chunks, sources


def prepare_pairs(pairs, sources):
    missing = {p["context"] for p in pairs if normalize(p["context"]) not in sources}
    if missing:
        raise ValueError(f"{len(missing)} QA contexts are not in the requirements file (QA and requirements from different runs?)")
    return [
        {
            **p,
            "source": sources[normalize(p["context"])],
            "rodzaj": REFUSAL if p["answer"] in REFUSAL_SENTENCES else ANSWERABLE,
        }
        for p in pairs
    ]


def split_by_group(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["source"]].append(pair)

    order = sorted(groups)
    random.Random(SEED).shuffle(order)

    splits = {"test": [], "val": [], "train": []}
    for source in order:
        refusals = sum(p["rodzaj"] == REFUSAL for p in splits["test"])
        if (len(splits["test"]) < TEST_SHARE * len(pairs) or refusals < MIN_REFUSALS
                or len(splits["test"]) - refusals < MIN_ANSWERABLE):
            target = "test"
        elif len(splits["val"]) < VAL_SHARE * len(pairs):
            target = "val"
        else:
            target = "train"
        splits[target].extend(groups[source])

    if len(splits["train"]) < len(pairs) / 2:
        raise ValueError(f"Not enough data to split: train has {len(splits['train'])} of {len(pairs)} pairs")
    return splits


def stems(text):
    return {s[:6] for s in re.findall(r"\w+", text.lower()) if len(s) > 3 or s.isdigit()}


def coverage(text, context):
    wanted = stems(text)
    return len(wanted & stems(context)) / len(wanted) if wanted else 1.0


def add_wrong_contexts(pairs, chunks, vectors, sources, model):
    # "Who is authorised" questions are skipped: almost every requirement names a role.
    candidates = [p for p in pairs
                 if p["rodzaj"] == ANSWERABLE and not p["question"].lower().startswith("kto")]
    random.Random(SEED).shuffle(candidates)
    target = round(WRONG_CONTEXT_SHARE * len(pairs))

    question_vectors = model.encode([f"query: {p['question']}" for p in candidates],
                           normalize_embeddings=True, show_progress_bar=False)
    new_pairs = []
    for pair, vector in zip(candidates, question_vectors):
        if len(new_pairs) == target:
            break
        for i in np.argsort(-(vectors @ vector))[:CANDIDATE_COUNT]:
            chunk = chunks[i]
            if sources[normalize(chunk)] == pair["source"]:
                continue
            if max(coverage(pair["answer"], chunk), coverage(pair["question"], chunk)) < MAX_COVERAGE:
                new_pairs.append({**pair, "context": chunk, "answer": REFUSAL_ANSWER, "rodzaj": WRONG_CONTEXT})
                break

    if len(new_pairs) < target:
        logger.warning(f"  Wrong contexts: only {len(new_pairs)} of {target} (other candidates might contain the answer)")
    return pairs + new_pairs


def check_disjoint(splits):
    for field in ("source", "context"):
        sets = {name: {p[field] for p in pairs if p["rodzaj"] != WRONG_CONTEXT} for name, pairs in splits.items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if sets[a] & sets[b]:
                raise ValueError(f"Leak between {a} and {b}: shared field '{field}'")


def build_splits(pairs, req_path):
    import torch
    from sentence_transformers import SentenceTransformer

    chunks, sources = load_sources(req_path)
    splits = split_by_group(prepare_pairs(pairs, sources))
    check_disjoint(splits)

    test_sources = {p["source"] for p in splits["test"]}
    chunks = [c for c in chunks if sources[normalize(c)] not in test_sources]
    model = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    vectors = encode_chunks(model, chunks)
    val_sources = {p["source"] for p in splits["val"]}
    val_mask = np.array([sources[normalize(c)] in val_sources for c in chunks])

    for name, mask in (("train", ~val_mask), ("val", val_mask)):
        selected = [c for c, m in zip(chunks, mask) if m]
        splits[name] = add_wrong_contexts(splits[name], selected, vectors[mask], sources, model)
        random.Random(SEED).shuffle(splits[name])

    for name, records in splits.items():
        counts = {r: sum(p["rodzaj"] == r for p in records) for r in (ANSWERABLE, REFUSAL, WRONG_CONTEXT)}
        logger.info(f"  {name:<5} {len(records):>5} records, {len({p['source'] for p in records})} PDF fragments, {counts}")
    return splits
