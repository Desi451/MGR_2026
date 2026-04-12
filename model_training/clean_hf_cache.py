import os
import shutil
from pathlib import Path

HUB_DIR = Path(os.path.expanduser("~/.cache/huggingface/hub"))

# Models we want to KEEP based on project files and user request:
# 1. CYFRAGOVPL/Llama-PLLuM-8B-instruct
# 2. speakleash/Bielik-4.5B-v3
# 3. intfloat/multilingual-e5-large (used in test scripts for similarities)
# 4. sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (used in test RAG scripts)

KEEP_MODELS = [
    "models--CYFRAGOVPL--Llama-PLLuM-8B-instruct",
    "models--speakleash--Bielik-4.5B-v3",
    "models--intfloat--multilingual-e5-large",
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
