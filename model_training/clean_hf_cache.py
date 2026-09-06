import os
import shutil
from pathlib import Path

HUB_DIR = Path(os.path.expanduser("~/.cache/huggingface/hub"))

# Modele faktycznie uzywane w projekcie (finetune.py, test_model_*_rag.py, rag_common.py)
KEEP_MODELS = [
    "models--CYFRAGOVPL--Llama-PLLuM-8B-instruct",
    "models--speakleash--Bielik-11B-v3.0-Instruct",
    "models--utter-project--EuroLLM-9B-Instruct",
    "models--intfloat--multilingual-e5-large",
    "models--sdadas--polish-reranker-large-ranknet",
    "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
]

def clean_hub():
    if not HUB_DIR.exists():
        print(f"Hub directory {HUB_DIR} does not exist.")
        return
        
    for item in HUB_DIR.iterdir():
        if item.is_dir() and item.name.startswith("models--"):
            if item.name not in KEEP_MODELS:
                print(f"Deleting unused model: {item.name}")
                try:
                    shutil.rmtree(item)
                    print(f"  -> Successfully deleted {item.name}")
                except Exception as e:
                    print(f"  -> Failed to delete {item.name}: {e}")
            else:
                print(f"Keeping active model: {item.name}")

if __name__ == "__main__":
    clean_hub()
