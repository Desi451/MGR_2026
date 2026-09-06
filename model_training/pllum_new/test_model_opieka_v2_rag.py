import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_common import run_cli

if __name__ == "__main__":
    run_cli(
        description="Test RAG dla Llama-PLLuM-8B-instruct (opieka_v2)",
        base_model="CYFRAGOVPL/Llama-PLLuM-8B-instruct",
        model_dir=os.path.dirname(os.path.abspath(__file__)),
        prompt_style="llama3",
        domain="opieka_v2",
    )
