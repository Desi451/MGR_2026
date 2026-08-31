import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_common import run_evaluation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = os.getenv("BIELIK_BASE_MODEL", "speakleash/Bielik-11B-v3.0-Instruct")
DEFAULT_ADAPTER = os.getenv("BIELIK_NEW_ADAPTER_PATH", os.path.join(SCRIPT_DIR, "model_uokik_v5"))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "test_results")

USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"
FAISS_TOP_K = int(os.getenv("FAISS_TOP_K", "5"))
RERANKER_MODEL = os.getenv("RAG_RERANKER_MODEL", "sdadas/polish-reranker-roberta-v3")


def main():
    parser = argparse.ArgumentParser(description="Test RAG dla modelu Bielik-11B")
    parser.add_argument("--base-model", default=BASE_MODEL, help="Nazwa lub ścieżka modelu bazowego")
    parser.add_argument("--adapter-path", default=DEFAULT_ADAPTER, help="Ścieżka do adaptera LoRA")
    parser.add_argument("--domain", default=None, help="uokik|rynek|opieka|opieka_v2 (domyślnie wykrywane z adaptera)")
    parser.add_argument("--num-questions", type=int, default=int(os.getenv("TEST_NUM_QUESTIONS", "100")))
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    if not os.path.isdir(args.adapter_path):
        parser.error(
            f"Adapter LoRA nie istnieje: {args.adapter_path}\n"
            f"Ustaw BIELIK_NEW_ADAPTER_PATH albo podaj --adapter-path wskazujący na istniejący katalog adaptera."
        )

    run_evaluation(
        base_model_name=args.base_model,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        domain=args.domain,
        num_questions=args.num_questions,
        set_pad_to_eos=True,
        prompt_style="chat_template",
        use_reranker=USE_RERANKER,
        reranker_model=RERANKER_MODEL,
        top_k_retriever=1,
        faiss_top_k=FAISS_TOP_K,
    )


if __name__ == "__main__":
    main()
