import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_common import run_cli

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    run_cli(
        description="Test RAG dla modelu Bielik-11B",
        base_model=os.getenv("BIELIK_BASE_MODEL", "speakleash/Bielik-11B-v3.0-Instruct"),
        default_adapter=os.getenv("BIELIK_NEW_ADAPTER_PATH",
                                  os.path.join(SCRIPT_DIR, "model_uokik_v5")),
        output_dir=os.path.join(SCRIPT_DIR, "test_results"),
        prompt_style="chat_template",
    )
