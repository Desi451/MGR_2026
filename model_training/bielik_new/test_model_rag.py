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
    parser.add_argument("--base-only", action="store_true",
                        help="Model bazowy bez adaptera LoRA — punkt odniesienia (wymaga --domain)")
    parser.add_argument("--split", choices=["all", "train", "val"], default="val",
                        help="Pula pytań: odtworzony podział train/val z treningu")
    parser.add_argument("--question-type", choices=["answerable", "refusal", "all"],
                        default="all", help="Domyślnie cały zbiór walidacyjny, bez filtrowania")
    parser.add_argument("--refusal-quota", type=float, default=None,
                        help="Stały udział odmów w próbce, np. 0.15 — losowanie warstwowe")
    parser.add_argument("--no-rag", action="store_true",
                        help="Bez retrievalu — kształt promptu zachowany, kontekst zastąpiony placeholderem")
    parser.add_argument("--no-bm25", action="store_true",
                        help="Wyszukiwanie samym FAISS, bez warstwy leksykalnej i fuzji RRF (ablacja)")
    parser.add_argument("--sample", action="store_true",
                        help="Generacja losowa; domyślnie zachłanna i deterministyczna")
    parser.add_argument("--run-tag", default=None, help="Etykieta doklejana do nazwy pliku wyników")
    args = parser.parse_args()

    adapter_path = None if args.base_only else args.adapter_path

    if args.base_only and not args.domain:
        parser.error("--base-only wymaga --domain, bo nie ma adaptera, z którego dałoby się ją wykryć.")
    if adapter_path is not None and not os.path.isdir(adapter_path):
        parser.error(
            f"Adapter LoRA nie istnieje: {adapter_path}\n"
            f"Ustaw BIELIK_NEW_ADAPTER_PATH albo podaj --adapter-path wskazujący na istniejący katalog adaptera."
        )

    run_evaluation(
        base_model_name=args.base_model,
        adapter_path=adapter_path,
        output_dir=args.output_dir,
        domain=args.domain,
        num_questions=args.num_questions,
        set_pad_to_eos=True,
        prompt_style="chat_template",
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


if __name__ == "__main__":
    main()
