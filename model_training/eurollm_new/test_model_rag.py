import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag_common import run_cli

if __name__ == "__main__":
    run_cli(
        description="Test RAG dla modelu EuroLLM-9B",
        base_model="utter-project/EuroLLM-9B-Instruct",
        model_dir=os.path.dirname(os.path.abspath(__file__)),
        prompt_style="chat_template",
        set_pad_to_eos=False,
        extra_model_kwargs={"pretraining_tp": 1},
    )
