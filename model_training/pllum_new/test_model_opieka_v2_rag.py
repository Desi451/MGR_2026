# -*- coding: utf-8 -*-
"""Test RAG dla Llama-PLLuM-8B-instruct (opieka_v2) — cienki wrapper na wspólny moduł rag_common.

Ujednolicony retriever: hybryda FAISS+BM25+RRF + reranker (TopK=1), tak samo jak Bielik/EuroLLM.
Prompt pozostaje w ręcznym formacie Llama-3 zgodnym z treningiem PLLuM (prompt_style="llama3").
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_common import run_evaluation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DOMAIN = "opieka_v2"
BASE_MODEL = "CYFRAGOVPL/Llama-PLLuM-8B-instruct"
ADAPTER = os.getenv("PLLUM_NEW_ADAPTER_PATH", os.path.join(SCRIPT_DIR, f"model_{DOMAIN}_v5"))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "test_results")

USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"
FAISS_TOP_K = int(os.getenv("FAISS_TOP_K", "5"))
RERANKER_MODEL = os.getenv("RAG_RERANKER_MODEL", "sdadas/polish-reranker-roberta-v3")


if __name__ == "__main__":
    run_evaluation(
        base_model_name=BASE_MODEL,
        adapter_path=ADAPTER,
        output_dir=OUTPUT_DIR,
        domain=DOMAIN,
        num_questions=int(os.getenv("TEST_NUM_QUESTIONS", "100")),
        set_pad_to_eos=True,
        prompt_style="llama3",
        use_reranker=USE_RERANKER,
        reranker_model=RERANKER_MODEL,
        top_k_retriever=1,
        faiss_top_k=FAISS_TOP_K,
    )
