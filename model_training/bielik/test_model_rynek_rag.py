# -*- coding: utf-8 -*-
import argparse
from datetime import datetime
import json
import random
import torch
from tqdm import tqdm
import numpy as np
import os
import re
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel
import faiss

# --- KONFIGURACJA ---

BASE_MODEL_NAME = "speakleash/Bielik-11B-v3.0-Instruct"
MODEL_PATH = "d:/MGR_2026/model_training/bielik/model_rynek_v1"

# Dataset do testowania — BEZ KONTEKSTU (Czyste pytania testowe z jsonl)
ORIGINAL_TEST_DATASET_PATH = "d:/MGR_2026/requirement_pipeline/datasets/jsonl/dataset_rynek.jsonl"

# Zależności do RAG-a (w bazie wiedzy)
FAISS_INDEX_PATH = "d:/MGR_2026/RAG/rynek/preprocessing_faiss_index.bin"
DOC_CHUNKS_PATH = "d:/MGR_2026/RAG/rynek/preprocessing_doc_chunks.json"

TOP_K_RETRIEVER = 2 # POBIERA I łączy 2 NAJLEPSZE ZNALEZIONE KONTEKSTY (bez rygorystycznych filtrów słownych!)

# Liczba pytań do testowania
NUM_QUESTIONS_TO_TEST = 100

# System prompt — MUSI być identyczny z treningowym (finetune_rynek.py)
SYSTEM_MESSAGE = (
    "Jesteś asystentem administracyjnym specjalizującym się w obsłudze Aplikacji RYNEK "
    "Urzędu Miasta Krakowa. Twoim zadaniem jest udzielanie precyzyjnych, rzeczowych odpowiedzi "
    "na pytania dotyczące procedur administracyjnych, obsługi spraw i wymagań funkcjonalnych systemu."
)

TEST_OUTPUT_DIR = "d:/MGR_2026/model_training/bielik/test_results"
SEED = 42

# --- Klasa RAGRetriever (Uproszczona wersja bez inwazyjnego filtrowania do testów) ---
class RAGRetriever:
    def __init__(self, index_path: str, chunks_path: str, device):
        print("Inicjalizacja RAGRetrievera dla ewaluacji...")
        self.device = device
        self.embedding_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device=self.device)
        self.index = faiss.read_index(index_path)
        with open(chunks_path, 'r', encoding='utf-8') as f:
            self.doc_chunks = json.load(f)
        print(f"Załadowano {len(self.doc_chunks)} chunków wiedzy.")

    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVER) -> str:
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Bierzemy i łączymy bezpośrednio najlepsze k wyniki wg miary kosinusowej!
        retrieved_contexts = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.doc_chunks):
                retrieved_contexts.append(self.doc_chunks[idx])
        
        return "\n---\n".join(retrieved_contexts)

# --- Funkcje pomocnicze ---
def load_jsonl(file_path: str) -> list:
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def sample_questions(dataset: list, num_questions: int, seed: int = SEED) -> list:
    random.seed(seed)
    if num_questions >= len(dataset):
        return dataset
    return random.sample(dataset, num_questions)

def build_prompt_with_rag(question: str, context: str) -> str:
    """Buduje prompt dokładając pobrany Kontekst RAG + Pytanie, zgodnie z oczekiwaniami modelu."""
    rag_user_message = f"Kontekst:\n{context}\n\nPytanie: {question}"
    return (
        f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n"
        f"<|im_start|>user\n{rag_user_message}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = stop_token_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return input_ids[0][-1] in self.stop_token_ids

def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_length = inputs["input_ids"].shape[1]

    # Bielik (Qwen2/ChatML): <|im_end|> jest jednocześnie eos_token
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop_tokens = [tokenizer.eos_token_id]
    if im_end_id is not None and im_end_id != tokenizer.unk_token_id and im_end_id not in stop_tokens:
        stop_tokens.append(im_end_id)
    stop_tokens = [tid for tid in stop_tokens if tid is not None]
    stopping_criteria = StoppingCriteriaList([StopOnTokens(stop_tokens)])

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,  # Zwiększone do 512, aby model mógł się wypowiedzieć
            temperature=0.1,
            top_p=1.0,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_tokens,
            stopping_criteria=stopping_criteria,
            # no_repeat_ngram_size=3 - ZAKOMENTOWANE: Niszczy polską gramatykę dla tokenizera Qwen2
            repetition_penalty=1.05, # ZMNIEJSZONE z 1.2
        )

    response_tokens = outputs[0][input_length:]
    raw_response = tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
    
    # Wyłączono agresywne obcinanie (funkcję _clean_degenerated_response) 
    # aby zobaczyć czysty surowy wynik ucinanego tekstu
    return raw_response

def _clean_degenerated_response(text: str) -> str:
    """Wykrywa i obcina zdegenerowane odpowiedzi (buzzword spirals, listy słów bez interpunkcji)."""
    import re
    
    # 1. Obetnij przy 5+ kolejnych słowach po angielsku (bez polskich znaków)
    #    Wzorzec: 5+ słów ASCII z rzędu bez polskich diakrytyków
    eng_pattern = re.compile(
        r'(?:\b[a-zA-Z][a-zA-Z-]*\b[\s,/]+){5,}',
    )
    match = eng_pattern.search(text)
    if match and match.start() > 50:  # nie obcinaj jeśli na samym początku
        text = text[:match.start()].rstrip(' ,;:-')
    
    # 2. Obetnij przy nadmiernej ilości słów bez interpunkcji (>15 słów bez . , ! ? ; :)
    words = text.split()
    no_punct_streak = 0
    cut_idx = None
    for i, word in enumerate(words):
        if any(p in word for p in '.!?;:'):
            no_punct_streak = 0
        else:
            no_punct_streak += 1
        if no_punct_streak >= 20:
            # Cofnij do ostatniego zdania
            cut_idx = i - 15
            break
    
    if cut_idx and cut_idx > 5:
        text = ' '.join(words[:cut_idx])
        # Znajdź ostatnią interpunkcję i obetnij
        last_punct = max(text.rfind('.'), text.rfind('!'), text.rfind('?'))
        if last_punct > len(text) // 3:
            text = text[:last_punct + 1]
    
    # 3. Obetnij wyciekające tokeny specjalne
    text = re.sub(r'<\|[^|]*\|>', '', text)
    text = re.sub(r'</?[a-z][^>]*>', '', text)  # HTML tags
    
    return text.strip()

def calculate_similarity(text1: str, text2: str, sim_model) -> float:
    if not text1 or not text2:
        return 0.0
    emb1 = sim_model.encode([text1], convert_to_tensor=True)
    emb2 = sim_model.encode([text2], convert_to_tensor=True)
    return torch.nn.functional.cosine_similarity(emb1, emb2).item()


# --- Główna funkcja ---
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")
    
    # 0. Inicjalizacja komponentu RAG
    rag_retriever = RAGRetriever(
        index_path=FAISS_INDEX_PATH,
        chunks_path=DOC_CHUNKS_PATH,
        device=device
    )

    # 1. Wczytaj model i tokenizer
    print(f"\nŁadowanie modelu bazowego: {BASE_MODEL_NAME}...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        pretraining_tp=1,
    )

    # Obsługa --no-lora: testowanie czystego modelu bazowego (diagnostyka)
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-lora', action='store_true', help='Testuj czysty model bazowy BEZ adaptera LoRA')
    args = parser.parse_args()

    if args.no_lora:
        print("[TRYB DIAGNOSTYCZNY] Testowanie CZYSTEGO modelu bazowego — BEZ adaptera LoRA")
        model = base_model
    else:
        print(f"Ładowanie adaptera LoRA z: {MODEL_PATH}...")
        model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    model.eval()
    print("Model językowy gotowy.")

    print("\nŁadowanie modelu do oceny podobieństwa...")
    similarity_model = SentenceTransformer('intfloat/multilingual-e5-large', device=device)

    # 3. Wczytanie zbioru *czystego*
    print(f"\nWczytywanie oryginalnego datasetu: {ORIGINAL_TEST_DATASET_PATH}")
    dataset = load_jsonl(ORIGINAL_TEST_DATASET_PATH)
    print(f"Łącznie próbek: {len(dataset)}")

    test_samples = sample_questions(dataset, NUM_QUESTIONS_TO_TEST)
    print(f"Wylosowano do testu RAG: {len(test_samples)} pytań (seed={SEED})")

    results_list = []
    similarities = []

    tested_model_label = "BASE (bez LoRA)" if args.no_lora else MODEL_PATH
    print(f"\n--- Rozpoczęcie testowania RAG z modelem: {tested_model_label} ---\n")

    for i, sample in enumerate(tqdm(test_samples, desc="Testowanie pytań RAG"), 1):
        messages = sample.get("messages", [])
        
        # Wyciągamy czyste pytanie z user i złotą odpowiedź
        raw_question = next((m["content"] for m in messages if m["role"] == "user"), "").strip()
        expected_answer = next((m["content"] for m in messages if m["role"] == "assistant"), "").strip()

        if not raw_question or not expected_answer:
            continue

        # RAG AKCJA: Pobierzemy kontekst na podstawie czystego pytania
        retrieved_context = rag_retriever.retrieve(raw_question)
        
        prompt = build_prompt_with_rag(raw_question, retrieved_context)
        generated = generate_response(model, tokenizer, prompt)
        similarity = calculate_similarity(generated, expected_answer, similarity_model)
        similarities.append(similarity)

        results_list.append({
            "question_id": i,
            "raw_question": raw_question,
            "retrieved_context": retrieved_context,
            "expected_answer": expected_answer,
            "generated_answer": generated,
            "similarity_score": round(similarity, 4),
        })

    avg_similarity = float(np.mean(similarities)) if similarities else 0.0

    print("\n--- Podsumowanie Testu RAG ---")
    print(f"Przetestowano pytań: {len(results_list)}")
    print(f"Średnie podobieństwo semantyczne: {avg_similarity:.4f}")

    final_result = {
        "metadata": {
            "test_type": "RAG_EVALUATION",
            "model_tested": "BASE_NO_LORA" if args.no_lora else MODEL_PATH,
            "base_model": BASE_MODEL_NAME,
            "lora_adapter": "NONE" if args.no_lora else MODEL_PATH,
            "dataset_questions": ORIGINAL_TEST_DATASET_PATH,
            "faiss_index": FAISS_INDEX_PATH,
            "num_questions": len(results_list),
            "avg_similarity_score": avg_similarity,
            "seed": SEED,
            "timestamp": datetime.now().isoformat(),
        },
        "results": results_list,
    }

    os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(TEST_OUTPUT_DIR, f"test_rynek_rag_{timestamp}.json")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=4)

    print(f"\nWyniki RAG zapisano w: {output_file}")


if __name__ == "__main__":
    main()
