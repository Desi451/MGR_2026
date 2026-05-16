import json
import torch
import faiss
import os
from sentence_transformers import SentenceTransformer
from typing import List
from tqdm import tqdm
import numpy as np

# --- WYBIERZ DOMENĘ (odkomentuj jedną) ---
DOMENA = "uokik"
# DOMENA = "opieka"
# DOMENA = "rynek"

# --- Ścieżki ---
BASE_DIR = os.path.dirname(__file__)

# Wejście: plain JSONL z create_dataset_fixed.py (samo pytanie + odpowiedź)
INPUT_PLAIN_JSONL = os.path.join(BASE_DIR, 'jsonl', f'dataset_{DOMENA}_plain.jsonl')

# Baza wiedzy RAG — te same req_*.json co zawsze (nie zmienione)
RAG_KNOWLEDGE_BASE = os.path.join(BASE_DIR, '..', 'requirement_pipeline', 'requirements', f'req_{DOMENA}.json')

# Indeksy FAISS — nowe, skierowane na RAG_NEW z modelem intfloat/multilingual-e5-large
FAISS_INDEX_PATH = f"d:/MGR_2026/RAG_NEW/{DOMENA}/preprocessing_faiss_index.bin"
DOC_CHUNKS_PATH  = f"d:/MGR_2026/RAG_NEW/{DOMENA}/preprocessing_doc_chunks.json"

# Wyjście: JSONL z dynamicznie pobranym kontekstem RAG
OUTPUT_RAG_JSONL = os.path.join(BASE_DIR, 'jsonl_with_context', f'dataset_{DOMENA}_rag.jsonl')

# --- Parametry RAG ---
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
TOP_K = 3


class RAGRetriever:
    def __init__(self, embedding_model_name: str, device: torch.device):
        print(f"Ładuję model embeddingów: {embedding_model_name}")
        self.device = device
        self.model = SentenceTransformer(embedding_model_name, device=device)
        self.index = None
        self.doc_chunks: List[str] = []

    def load_index(self) -> bool:
        if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(DOC_CHUNKS_PATH):
            print(f"Brak indeksu w {FAISS_INDEX_PATH}")
            return False
        print(f"Wczytuję istniejący indeks FAISS: {FAISS_INDEX_PATH}")
        self.index = faiss.read_index(FAISS_INDEX_PATH)
        with open(DOC_CHUNKS_PATH, 'r', encoding='utf-8') as f:
            self.doc_chunks = json.load(f)
        print(f"Indeks wczytany ({len(self.doc_chunks)} chunków).")
        return True

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[str]:
        if self.index is None:
            return []
        
        # Model E5-large wymaga domyślnego prefiksu 'query: ' do zapytań!
        q_text = f"query: {query}"
        
        # Oczekiwane normalize_embeddings=True dla faiss.IndexFlatIP
        q_emb = self.model.encode([q_text], convert_to_numpy=True, normalize_embeddings=True)
        _, indices = self.index.search(q_emb, top_k)
        
        results = []
        for i in indices[0]:
            if i != -1 and i < len(self.doc_chunks):
                results.append(self.doc_chunks[i])
        return results


def create_rag_dataset():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Urządzenie: {device}")

    retriever = RAGRetriever(EMBEDDING_MODEL, device)
    if not retriever.load_index():
        print("BŁĄD: Należy najpierw wygenerować główny indeks przez skrypt RAG_NEW/build_index.py!")
        return

    # Wczytaj plain JSONL
    dataset = []
    print(f"\nWczytuję: {INPUT_PLAIN_JSONL}")
    if not os.path.exists(INPUT_PLAIN_JSONL):
        print(f"Błąd! Plik wejściowy {INPUT_PLAIN_JSONL} nie został znaleziony.")
        return
        
    with open(INPUT_PLAIN_JSONL, 'r', encoding='utf-8') as f:
        for line in f:
            dataset.append(json.loads(line))
    print(f"Wczytano {len(dataset)} przykładów.")

    os.makedirs(os.path.dirname(OUTPUT_RAG_JSONL), exist_ok=True)

    with open(OUTPUT_RAG_JSONL, 'w', encoding='utf-8') as f_out:
        for example in tqdm(dataset, desc=f"RAG retrieval [{DOMENA}]"):
            user_content = ""
            assistant_content = ""

            for msg in example["messages"]:
                if msg["role"] == "user":
                    user_content = msg["content"].strip()
                elif msg["role"] == "assistant":
                    assistant_content = msg["content"].strip()

            if not user_content or not assistant_content:
                continue

            # Odpytanie FAISS - bez pośrednika best_context(!), aby nie tracić semantycznego powiązania
            candidates = retriever.retrieve(user_content, top_k=TOP_K)
            
            # Zebranie kontekstu za pomocą separatora --- jak w docelowo najlepiej działającym RAG
            if len(candidates) > 0:
                context = "\n---\n".join(candidates)
            else:
                context = ""

            # Zbuduj pełen i logiczny prompt
            user_with_ctx = (
                f"Kontekst:\n{context}\n\n"
                f"Pytanie: {user_content}"
            )

            obj = {
                "messages": [
                    {"role": "user",      "content": user_with_ctx},
                    {"role": "assistant", "content": assistant_content}
                ]
            }
            f_out.write(json.dumps(obj, ensure_ascii=False) + '\n')

    print(f"\nGotowe! RAG dataset zapisany: {OUTPUT_RAG_JSONL}")
    print(f"Rekordów w wyindeksowanym datasetcie wejściowym: {len(dataset)}")


if __name__ == "__main__":
    create_rag_dataset()
