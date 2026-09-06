import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_common import run_cli

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DOMAIN = "opieka_v2"

if __name__ == "__main__":
    run_cli(
        description=f"Test RAG dla Llama-PLLuM-8B-instruct ({DOMAIN})",
        base_model="CYFRAGOVPL/Llama-PLLuM-8B-instruct",
        default_adapter=os.getenv("PLLUM_NEW_ADAPTER_PATH",
                                  os.path.join(SCRIPT_DIR, f"model_{DOMAIN}_v5")),
        output_dir=os.path.join(SCRIPT_DIR, "test_results"),
        prompt_style="llama3",
        domain=DOMAIN,
    )
