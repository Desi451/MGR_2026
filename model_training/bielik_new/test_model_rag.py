import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_common import run_cli

if __name__ == "__main__":
    run_cli(
        description="Test RAG dla modelu Bielik-11B",
        base_model="speakleash/Bielik-11B-v3.0-Instruct",
        model_dir=os.path.dirname(os.path.abspath(__file__)),
        prompt_style="chat_template",
    )
