"""
02_build_optimized_v2.py
=========================
Krok 4 pipeline'u req_pipe_fixed:
  - Wczytuje dataset z RAG context (jsonl_with_context/)
  - Dodaje system prompt do każdego przykładu
  - Czyści "AI slop" (Oczywiście!, Chętnie pomoże, itp.)
  - Generuje ~25% negatywnych przykładów (odmowy)
    → losowe zestawienie pytania z NIEpasującym kontekstem
  - Zapisuje do jsonl_optimized/

Użycie:
  Ustaw DOMENA poniżej i uruchom skrypt.
"""

import json
import os
import random
import re
from tqdm import tqdm

# --- WYBIERZ DOMENĘ ---
DOMENA = "uokik"
# DOMENA = "opieka"
# DOMENA = "rynek"

BASE_DIR = os.path.dirname(__file__)

# WEJŚCIE: kontekst bezpośredni z qa_data (NIE z FAISS retrieval!)
# Powód: FAISS retrieval ma 42.5% niedopasowań w danych treningowych,
# bo szuka krótkim pytaniem w długich chunkach (asymetryczne wyszukiwanie).
# FAISS jest potrzebny tylko przy INFERENCJI — nie do generowania treningu.
INPUT_RAG_JSONL = os.path.join(
    BASE_DIR, '..', 'req_pipe_fixed', 'jsonl', f'dataset_{DOMENA}_rag.jsonl'
)
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'req_pipe_fixed', 'jsonl_optimized')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f'dataset_{DOMENA}_optimized.jsonl')

# --- Parametry ---
NEGATIVE_RATIO = 0.25   # 25% przykładów negatywnych
RANDOM_SEED    = 42
MIN_OVERLAP_THRESHOLD = 0.25  # overlap słów kluczowych poniżej tego = "niepasujący kontekst"

# --- System prompt ---
SYSTEM_PROMPT = (
    "Jesteś asystentem AI specjalizującym się w analizie wymagań systemów informatycznych "
    "dla instytucji publicznych. "
    "Odpowiadasz WYŁĄCZNIE na podstawie dostarczonego kontekstu (historyjki użytkownika "
    "i kryteriów akceptacji). "
    "Jeśli dostarczony kontekst nie zawiera odpowiedzi na pytanie, odpowiedz dokładnie: "
    "\"Na podstawie dostarczonego kontekstu nie mogę udzielić odpowiedzi na to pytanie.\" "
    "Nie dodajesz żadnych informacji spoza kontekstu. Odpowiadasz zwięźle i konkretnie po polsku."
)

# --- Warianty odmowy (losowe, żeby nie było monotonicznie) ---
REFUSAL_VARIANTS = [
    "Na podstawie dostarczonego kontekstu nie mogę udzielić odpowiedzi na to pytanie.",
    "Dostarczony kontekst nie zawiera informacji potrzebnych do odpowiedzi na to pytanie.",
    "Przekazany fragment nie obejmuje tego zagadnienia — nie mogę udzielić odpowiedzi bez odpowiednich danych.",
    "Na podstawie dostarczonego kontekstu nie posiadam wystarczających informacji, aby odpowiedzieć na to pytanie.",
]

# --- Frazy "AI slop" do usunięcia z odpowiedzi ---
SLOP_PATTERNS = [
    r"^Oczywiście[,!]?\s*",
    r"^Chętnie\s+\w+[,!]?\s*",
    r"^Dziękuję za pytanie[,!]?\s*",
    r"^Dziękuję za\s+\w+[,!]?\s*",
    r"^Świetne pytanie[,!]?\s*",
    r"^Z przyjemnością\s+",
    r"^Jasne[,!]?\s*",
    r"^Absolutnie[,!]?\s*",
    r"^Oczywiście,\s+pomogę\s+",
    r"^Rozumiem[,!]?\s*",
]


def clean_slop(text: str) -> str:
    """Usuwa stereotypowe wstępy AI z odpowiedzi."""
    for pattern in SLOP_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    return text.strip()


def extract_parts(example: dict):
    """Wyciąga treść wiadomości user i assistant z przykładu JSONL."""
    user_content = ""
    assistant_content = ""
    for msg in example.get("messages", []):
        if msg["role"] == "user":
            user_content = msg["content"]
        elif msg["role"] == "assistant":
            assistant_content = msg["content"]
    return user_content, assistant_content


def split_context_question(user_content: str):
    """Dzieli pole user na (kontekst, pytanie)."""
    match = re.search(r"Kontekst:\n(.*?)\n\nPytanie:\s*(.*)", user_content, re.DOTALL)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    # Fallback — brak struktury
    return user_content, user_content


def build_user_message(context: str, question: str) -> str:
    return f"Kontekst:\n{context}\n\nPytanie: {question}"


def keyword_overlap(text_a: str, text_b: str) -> float:
    """Procent wspólnych słów kluczowych (≥5 znaków) między dwoma tekstami."""
    words_a = set(re.findall(r'\b\w{5,}\b', text_a.lower()))
    words_b = set(re.findall(r'\b\w{5,}\b', text_b.lower()))
    if not words_a:
        return 0.0
    return len(words_a & words_b) / len(words_a)


def main():
    random.seed(RANDOM_SEED)

    if not os.path.exists(INPUT_RAG_JSONL):
        print(f"BŁAD: Plik wejściowy nie istnieje: {INPUT_RAG_JSONL}")
        return

    # --- Wczytaj dataset ---
    raw_dataset = []
    with open(INPUT_RAG_JSONL, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                raw_dataset.append(json.loads(line))

    print(f"\nWczytano: {len(raw_dataset)} przykładów z {INPUT_RAG_JSONL}")

    # --- Parsuj i czyść ---
    parsed = []
    for ex in tqdm(raw_dataset, desc="Parsowanie i czyszczenie"):
        user, assistant = extract_parts(ex)
        context, question = split_context_question(user)
        answer_clean = clean_slop(assistant)
        parsed.append({
            "context":  context,
            "question": question,
            "answer":   answer_clean
        })

    # --- Zbuduj przykłady POZYTYWNE (z system promptem) ---
    positive_examples = []
    for p in parsed:
        obj = {
            "messages": [
                {"role": "system",    "content": SYSTEM_PROMPT},
                {"role": "user",      "content": build_user_message(p["context"], p["question"])},
                {"role": "assistant", "content": p["answer"]}
            ]
        }
        positive_examples.append(obj)

    print(f"Pozytywne przykłady: {len(positive_examples)}")

    # --- Zbuduj przykłady NEGATYWNE (odmowy) ---
    n_negatives = int(len(positive_examples) * NEGATIVE_RATIO)
    negatives = []
    attempts = 0
    max_attempts = n_negatives * 20

    while len(negatives) < n_negatives and attempts < max_attempts:
        attempts += 1
        q_idx = random.randint(0, len(parsed) - 1)
        c_idx = random.randint(0, len(parsed) - 1)

        if q_idx == c_idx:
            continue

        question = parsed[q_idx]["question"]
        context  = parsed[c_idx]["context"]

        # Sprawdź czy kontekst faktycznie nie pasuje do pytania
        overlap = keyword_overlap(question, context)
        if overlap >= MIN_OVERLAP_THRESHOLD:
            continue  # Za duże podobieństwo — pomiń

        refusal = random.choice(REFUSAL_VARIANTS)
        obj = {
            "messages": [
                {"role": "system",    "content": SYSTEM_PROMPT},
                {"role": "user",      "content": build_user_message(context, question)},
                {"role": "assistant", "content": refusal}
            ]
        }
        negatives.append(obj)

    print(f"Negatywne przykłady (odmowy): {len(negatives)}")

    if len(negatives) < n_negatives * 0.8:
        print(f"[UWAGA] Udało się wygenerować tylko {len(negatives)}/{n_negatives} negatywnych.")
        print("        Rozważ obniżenie MIN_OVERLAP_THRESHOLD.")

    # --- Połącz i przetasuj ---
    all_examples = positive_examples + negatives
    random.shuffle(all_examples)

    # --- Zapisz ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')

    # --- Podsumowanie ---
    total = len(all_examples)
    neg_pct = len(negatives) / total * 100 if total > 0 else 0

    print(f"\n{'='*60}")
    print(f"  02_build_optimized_v2.py — domena: {DOMENA.upper()}")
    print(f"  Łącznie przykładów   : {total}")
    print(f"  Pozytywnych          : {len(positive_examples)} ({100-neg_pct:.1f}%)")
    print(f"  Negatywnych (odmowy) : {len(negatives)} ({neg_pct:.1f}%)")
    print(f"  Plik wyjściowy       : {OUTPUT_FILE}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
