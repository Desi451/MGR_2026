# -*- coding: utf-8 -*-
"""Test RAG dla Llama-PLLuM-8B-instruct (opieka_v2) — cienki wrapper na wspólny moduł rag_common.

Ujednolicony retriever: hybryda FAISS+BM25+RRF + reranker (TopK=1), tak samo jak Bielik/EuroLLM.
Prompt pozostaje w ręcznym formacie Llama-3 zgodnym z treningiem PLLuM (prompt_style="llama3").
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_common import build_eval_cli, resolve_adapter, run_evaluation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DOMAIN = "opieka_v2"
BASE_MODEL = "CYFRAGOVPL/Llama-PLLuM-8B-instruct"
ADAPTER = os.getenv("PLLUM_NEW_ADAPTER_PATH", os.path.join(SCRIPT_DIR, f"model_{DOMAIN}_v5"))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "test_results")

USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"
FAISS_TOP_K = int(os.getenv("FAISS_TOP_K", "5"))
RERANKER_MODEL = os.getenv("RAG_RERANKER_MODEL", "sdadas/polish-reranker-roberta-v3")


if __name__ == "__main__":
    parser = build_eval_cli(
        description=f"Test RAG dla Llama-PLLuM-8B-instruct ({DOMAIN})",
        base_model=BASE_MODEL,
        default_adapter=ADAPTER,
        output_dir=OUTPUT_DIR,
    )
    args = parser.parse_args()

    run_evaluation(
        base_model_name=args.base_model,
        adapter_path=resolve_adapter(parser, args),
        output_dir=args.output_dir,
        domain=DOMAIN,
        num_questions=args.num_questions,
        set_pad_to_eos=True,
        prompt_style="llama3",
        use_reranker=USE_RERANKER,
        reranker_model=RERANKER_MODEL,
        top_k_retriever=1,
        faiss_top_k=FAISS_TOP_K,
        split=args.split,
        question_type=args.question_type,
        refusal_quota=args.refusal_quota,
        use_rag=not args.no_rag,
        use_bm25=not args.no_bm25,
        do_sample=args.sample,
        run_tag=args.run_tag,
    )
