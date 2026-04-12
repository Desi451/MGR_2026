import json
import torch
import faiss
import os
import re
from sentence_transformers import SentenceTransformer
from typing import List, Tuple
from tqdm import tqdm
import numpy as np

# --- Ścieżki do modeli i danych ---
# Model do tworzenia embeddingów dla RAG
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# --- Zestaw domyślnych ścieżek dla poszczególnych baz danych ---

# DLA RYNEK:
# ORIGINAL_TRAIN_DATASET_PATH = "d:/MGR_2026/requirement_pipeline/datasets/jsonl/dataset_rynek.jsonl"
# RAG_KNOWLEDGE_BASE_PATH = "d:/MGR_2026/requirement_pipeline/requirements/req_rynek.json" 
# OUTPUT_DATASET_PATH = "d:/MGR_2026/requirement_pipeline/datasets/jsonl_with_context/dataset_rynek_rag.jsonl"
# FAISS_INDEX_PATH = "d:/MGR_2026/RAG/rynek/preprocessing_faiss_index.bin"
# DOC_CHUNKS_PATH = "d:/MGR_2026/RAG/rynek/preprocessing_doc_chunks.json"

# DLA OPIEKA:
# ORIGINAL_TRAIN_DATASET_PATH = "d:/MGR_2026/requirement_pipeline/datasets/jsonl/dataset_opieka.jsonl"
# RAG_KNOWLEDGE_BASE_PATH = "d:/MGR_2026/requirement_pipeline/requirements/req_opieka.json"
# OUTPUT_DATASET_PATH = "d:/MGR_2026/requirement_pipeline/datasets/jsonl_with_context/dataset_opieka_rag.jsonl"
# FAISS_INDEX_PATH = "d:/MGR_2026/RAG/opieka/preprocessing_faiss_index.bin"
# DOC_CHUNKS_PATH = "d:/MGR_2026/RAG/opieka/preprocessing_doc_chunks.json"

# DLA UOKiK:
ORIGINAL_TRAIN_DATASET_PATH = "d:/MGR_2026/requirement_pipeline/datasets/jsonl/dataset_uokik.jsonl"
RAG_KNOWLEDGE_BASE_PATH = "d:/MGR_2026/requirement_pipeline/requirements/req_uokik.json"
OUTPUT_DATASET_PATH = "d:/MGR_2026/requirement_pipeline/datasets/jsonl_with_context/dataset_uokik_rag.jsonl"
FAISS_INDEX_PATH = "d:/MGR_2026/RAG/uokik/preprocessing_faiss_index.bin"
DOC_CHUNKS_PATH = "d:/MGR_2026/RAG/uokik/preprocessing_doc_chunks.json"

# --- Parametry RAG ---
TOP_K_RETRIEVER = 3  # Pobieramy 5 kandydatów, potem wybieramy najlepszy

# --- System message (pusty/None = bez system promptu) ---
SYSTEM_MESSAGE = ""


# --- Klasa RAGRetriever (do przygotowania danych) ---
class RAGRetriever:
    def __init__(self, embedding_model_name: str, device: torch.device):
        print("Inicjalizuję Retriever z modelem SentenceTransformer...")
        self.device = device
        self.model = SentenceTransformer(embedding_model_name, device=device)
        self.index = None
        self.doc_chunks = []
        print("Retriever zainicjalizowany.")

    def _create_chunks(self, documents: List[str]) -> List[str]:
        """
        Tworzy chunks z dokumentów. 
        Każde wymaganie (user_story + acceptance_criteria) jest traktowane jako jeden chunk.
        Nie dzielimy wymagań na mniejsze części, aby uniknąć ich nakładania się.
        """
        print(f"Przygotowuję {len(documents)} fragmentów jako chunks...")
        # Dokumenty zostały już podzielone pojedynczo w _load_documents_from_json, więc je tylko zwracamy
        all_chunks = [doc for doc in documents if doc.strip()]
        print(f"Utworzono {len(all_chunks)} chunks (każdy chunk to 1 historyjka + 1 kryterium).")
        return all_chunks

    def _load_documents_from_json(self, file_path: str) -> List[str]:
        documents = []
        print(f"Wczytuję i przetwarzam dokumenty RAG z pliku JSON: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
                if not isinstance(json_data, list):
                    print(f"BŁĄD: Oczekiwano, że plik JSON {file_path} będzie zawierał listę obiektów.")
                    return []
                for data in json_data:
                    user_story = data.get("historia_uzytkownika", "")
                    acceptance_criteria = data.get("kryteria_akceptacji", [])
                    if acceptance_criteria:
                        for criterion in acceptance_criteria:
                            full_text = f"Historyjka użytkownika: {user_story}\nKryterium akceptacji:\n- {criterion}"
                            if full_text.strip() and user_story:
                                documents.append(full_text.strip())
                    else:
                        if user_story:
                            documents.append(f"Historyjka użytkownika: {user_story}")
            print(f"Przetworzono {len(documents)} dokumentów RAG.")
            return documents
        except FileNotFoundError:
            print(f"BŁĄD: Plik bazy wiedzy RAG {file_path} nie został znaleziony.")
            return []
        except json.JSONDecodeError:
            print(f"BŁĄD: Plik {file_path} zawiera niepoprawny format JSON.")
            return []

    def get_embeddings(self, texts: List[str], show_progress_bar: bool = False) -> np.ndarray:
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=show_progress_bar)
        faiss.normalize_L2(embeddings)
        return embeddings

    def build_vector_store(self, dataset_path: str):
        print("\n--- Rozpoczynam budowanie wektorowej bazy danych RAG ---")
        processed_documents = self._load_documents_from_json(dataset_path)
        if not processed_documents:
            print("Nie znaleziono dokumentów RAG. Przerywam budowanie bazy.")
            return
        self.doc_chunks = self._create_chunks(processed_documents)
        print("Generuję embeddingi dla bazy wiedzy...")
        embeddings = self.get_embeddings(self.doc_chunks, show_progress_bar=True)
        print("Buduję indeks FAISS...")
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(d)
        self.index.add(embeddings)
        print(f"Zapisuję indeks FAISS do pliku: {FAISS_INDEX_PATH}")
        os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        print(f"Zapisuję fragmenty dokumentów do pliku: {DOC_CHUNKS_PATH}")
        os.makedirs(os.path.dirname(DOC_CHUNKS_PATH), exist_ok=True)
        with open(DOC_CHUNKS_PATH, 'w', encoding='utf-8') as f:
            json.dump(self.doc_chunks, f, ensure_ascii=False, indent=4)
        print("--- Zakończono budowanie wektorowej bazy danych RAG ---")

    def load_vector_store(self):
        if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(DOC_CHUNKS_PATH):
            return False
        print("Wczytuję istniejącą wektorową bazę danych RAG...")
        self.index = faiss.read_index(FAISS_INDEX_PATH)
        with open(DOC_CHUNKS_PATH, 'r', encoding='utf-8') as f:
            self.doc_chunks = json.load(f)
        print("Baza wektorowa RAG wczytana pomyślnie.")
        return True

    def retrieve(self, query: str, top_k: int) -> List[str]:
        if self.index is None: return []
        query_embedding = self.get_embeddings([query])
        _, indices = self.index.search(query_embedding, top_k)
        return [self.doc_chunks[i] for i in indices[0]]
    
    def _get_operation_type(self, text: str) -> Tuple[str, str]:
        """
        Wykrywa typ operacji w tekście: (kierunek, akcja)
        kierunek: 'upload', 'download', 'create', 'retrieve', 'unknown'
        akcja: 'send', 'receive', 'generate', 'read', 'transfer', 'unknown'
        """
        text_lower = text.lower()
        
        # Upload/send/transfer operations
        upload_keywords = ['przekazywanie', 'przekazanie', 'wysyłanie', 'wysyłka', 'wysłać', 
                          'przekazać', 'do ezd', 'do systemu', 'akceptacji', 'zatwierdzić']
        # Download/receive operations  
        download_keywords = ['pobieranie', 'pobranie', 'pobrać', 'pobierać', 'z ezd', 
                            'ze systemu', 'załączniki', 'załącznik', 'otwierane', 'otwarcie']
        # Create/generate operations
        create_keywords = ['generowanie', 'generowanie', 'tworzenie', 'tworzyć', 'generować',
                          'sporządzanie', 'sporządzić', 'tworzone', 'wytworzone', 'szablon']
        # Read/retrieve operations
        read_keywords = ['wyświetlanie', 'wyświetlanie', 'przeglądanie', 'przeglądać',
                        'dostęp', 'dostępne', 'dostęp do', 'widoczne']
        
        # Sprawdź kierunek operacji
        direction = 'unknown'
        action = 'unknown'
        
        upload_score = sum(1 for kw in upload_keywords if kw in text_lower)
        download_score = sum(1 for kw in download_keywords if kw in text_lower)
        create_score = sum(1 for kw in create_keywords if kw in text_lower)
        read_score = sum(1 for kw in read_keywords if kw in text_lower)
        
        # Priorytet: download > upload > create > read (bardziej specyficzne operacje)
        # Wybieramy największy score, a przy remisie priorytetyzujemy download
        scores = {
            'download': download_score,
            'upload': upload_score,
            'create': create_score,
            'retrieve': read_score
        }
        
        max_score = max(scores.values())
        if max_score == 0:
            direction = 'unknown'
            action = 'unknown'
        else:
            # Jeśli jest remis, priorytetyzuj: download > upload > create > retrieve
            if scores['download'] == max_score:
                direction = 'download'
                action = 'receive'
            elif scores['upload'] == max_score:
                direction = 'upload'
                action = 'send'
            elif scores['create'] == max_score:
                direction = 'create'
                action = 'generate'
            else:
                direction = 'retrieve'
                action = 'read'
        
        return (direction, action)
    
    def select_best_context(self, query: str, candidates: List[str]) -> str:
        """
        Wybiera najlepszy kontekst z listy kandydatów na podstawie:
        1. Semantycznego podobieństwa (już posortowane przez retrieve)
        2. Zgodności operacji (upload/download, create/read)
        3. Overlap kluczowych słów
        """
        if not candidates:
            return ""
        
        # Jeśli tylko jeden kandydat, zwróć go
        if len(candidates) == 1:
            return candidates[0]
        
        query_lower = query.lower()
        query_operation = self._get_operation_type(query)
        
        best_score = -1
        best_context = candidates[0]  # Domyślnie pierwszy (najbardziej semantycznie podobny)
        
        for context in candidates:
            context_lower = context.lower()
            context_operation = self._get_operation_type(context)
            
            score = 0
            
            # 1. Zgodność operacji (najważniejsze!)
            if query_operation[0] == context_operation[0] and query_operation[0] != 'unknown':
                score += 10  # Duży bonus za zgodność kierunku operacji
            elif query_operation[0] != 'unknown' and context_operation[0] != 'unknown':
                # Różne operacje - duża kara
                if (query_operation[0] == 'upload' and context_operation[0] == 'download') or \
                   (query_operation[0] == 'download' and context_operation[0] == 'upload') or \
                   (query_operation[0] == 'create' and context_operation[0] == 'retrieve') or \
                   (query_operation[0] == 'retrieve' and context_operation[0] == 'create'):
                    score -= 10  # Duża kara za przeciwne operacje
            
            # 2. Overlap kluczowych słów (rzeczowniki, czasowniki)
            query_words = set(re.findall(r'\b\w{4,}\b', query_lower))
            context_words = set(re.findall(r'\b\w{4,}\b', context_lower))
            overlap = query_words.intersection(context_words)
            
            if query_words:
                overlap_ratio = len(overlap) / len(query_words)
                score += overlap_ratio * 5
            
            # 3. Występowanie kluczowych terminów domenowych
            domain_terms = ['ezd puw', 'aplikacja rynek', 'system', 'dokument', 'sprawa', 
                          'kontrahent', 'załącznik', 'wniosek', 'integracja', 'rest', 'api']
            for term in domain_terms:
                if term in query_lower and term in context_lower:
                    score += 1
            
            # Aktualizuj najlepszy wynik
            if score > best_score:
                best_score = score
                best_context = context
        
        return best_context


def create_rag_dataset():
    """
    Główna funkcja, która tworzy nowy zbiór danych w formacie RAG.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")

    # --- Krok 1: Inicjalizacja RAG Retriever ---
    retriever = RAGRetriever(embedding_model_name=EMBEDDING_MODEL, device=device)
    if not retriever.load_vector_store():
        retriever.build_vector_store(dataset_path=RAG_KNOWLEDGE_BASE_PATH)

    # --- Krok 2: Wczytanie oryginalnego zbioru danych ---
    original_dataset = []
    print(f"\nWczytuję oryginalny zbiór danych z: {ORIGINAL_TRAIN_DATASET_PATH}")
    with open(ORIGINAL_TRAIN_DATASET_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            original_dataset.append(json.loads(line))
    print(f"Wczytano {len(original_dataset)} przykładów.")

    # --- Krok 3: Przetwarzanie i zapisywanie nowego zbioru danych ---
    print(f"\nRozpoczynam tworzenie nowego zbioru danych w: {OUTPUT_DATASET_PATH}")
    # Tworzenie katalogów jeśli nie istnieją
    os.makedirs(os.path.dirname(OUTPUT_DATASET_PATH), exist_ok=True)
    with open(OUTPUT_DATASET_PATH, 'w', encoding='utf-8') as f_out:
        for example in tqdm(original_dataset, desc="Przetwarzanie przykładów"):
            user_content = ""
            assistant_content = ""
            system_content = ""

            for msg in example["messages"]:
                if msg["role"] == "system":
                    system_content = msg["content"].strip()
                elif msg["role"] == "user":
                    user_content = msg["content"].strip()
                elif msg["role"] == "assistant":
                    assistant_content = msg["content"].strip()
            
            if not user_content or not assistant_content:
                continue

            full_question_text = f"{system_content}\n{user_content}" if system_content else user_content
            
            # Wyszukanie kilku kandydatów kontekstu dla pytania
            candidate_contexts = retriever.retrieve(full_question_text, top_k=TOP_K_RETRIEVER)
            
            # Wybór najlepszego kontekstu na podstawie logiki (operacje, słowa kluczowe)
            best_context = retriever.select_best_context(full_question_text, candidate_contexts)
            context_str = best_context

            # Zbudowanie w formacie ChatML (identycznie jak w test_model_rag.py, linia 218-227)
            user_prompt_content = (
                f"Kontekst:\n{context_str}\n\n"
                f"Pytanie: {full_question_text.strip()}"
            )
            
            # Format messages (zgodny z format_instruction w eurollm_finetune.py)
            messages = []
            
            # Dodaj system message tylko jeśli jest ustawiony i nie jest pusty
            if SYSTEM_MESSAGE and SYSTEM_MESSAGE.strip():
                messages.append({
                    "role": "system",
                    "content": SYSTEM_MESSAGE.strip()
                })
            
            messages.append({
                "role": "user",
                "content": user_prompt_content
            })
            
            messages.append({
                "role": "assistant",
                "content": assistant_content.strip()
            })
            
            new_example = {"messages": messages}
            f_out.write(json.dumps(new_example, ensure_ascii=False) + '\n')

    print("\n--- Zakończono! ---")
    print(f"Nowy zbiór danych został pomyślnie zapisany w pliku: {OUTPUT_DATASET_PATH}")
    print("\nFormat datasetu:")
    print("- Format 'messages' (zgodny z test_model_rag.py)")
    print("- System message: automatycznie dodany")
    print("- User message: kontekst z RAG + pytanie")
    print("- Assistant message: odpowiedź")
    print("\nJak użyć:")
    print("1. W pliku eurollm_finetune.py zmień DATASET_PATH na ścieżkę do nowego pliku")
    print("2. Format jest już zgodny z format_instruction - gotowe do użycia!")


if __name__ == "__main__":
    create_rag_dataset()
