import json
import os

# ------- KONFIGURACJA -------
INPUT_DIR = r'D:\MGR_2026\requirement_pipeline\datasets\jsonl_with_context'
OUTPUT_DIR = r'D:\MGR_2026\requirement_pipeline\datasets\jsonl_optimized'
MAX_QA_PER_CONTEXT = 4  # Maksymalna liczba par QA dla jednego kontekstu (Downsampling)
MISMATCH_THRESHOLD = 0.2 # Poniżej 20% pokrycia słów kluczowych uznajemy za halucynację

SYSTEM_PROMPT = {
    "role": "system", 
    "content": "Jesteś precyzyjnym asystentem systemowym. Twoim zadaniem jest odpowiadanie na pytania użytkownika opierając się WYŁĄCZNIE na dostarczonym kontekście dokumentacji. Odpowiadaj zwięźle. Jeśli w kontekście brakuje informacji niezbędnych do odpowiedzi, napisz dokładnie: 'Brak takich informacji w dostarczonym kontekście.'"
}

# Typowe wstępy, które chcemy usunąć, jeśli występują na początku (tzw. AI Slop)
SLOP_PREFIXES = [
    "aby zapewnić bezpieczeństwo danych",
    "aby zapewnić bezpieczeństwo i",
    "w celu zapewnienia bezpieczeństwa",
    "jednym z potencjalnych problemów",
    "jednym z potencjalnych wyzwań",
    "potencjalne problemy związane z",
    "potencjalne problemy mogą"
]

def clean_answer(answer):
    """Usuwa tzw. AI slop z początku odpowiedzi."""
    ans_lower = answer.lower()
    for prefix in SLOP_PREFIXES:
        if ans_lower.startswith(prefix):
            # Szukamy końca pierwszego zdania
            idx = answer.find('.')
            if idx != -1 and idx < len(answer) - 2:
                # Zwracamy resztę odpowiedzi po pierwszym zdaniu
                return answer[idx+1:].strip()
    return answer.strip()

def process_datasets():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.jsonl')]

    for filename in files:
        input_path = os.path.join(INPUT_DIR, filename)
        output_name = filename.replace('.jsonl', '_optimized.jsonl')
        output_path = os.path.join(OUTPUT_DIR, output_name)
        
        print(f"\nPrzetwarzanie: {filename} ...")
        context_counter = {}
        processed_data = []
        stats = {"total": 0, "negative_examples": 0, "downsampled_dropped": 0, "cleaned_slop": 0}

        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                stats["total"] += 1
                try:
                    item = json.loads(line)
                except:
                    continue
                
                messages = item.get('messages', [])
                if not messages:
                    continue

                user_msg = messages[0]['content']
                assistant_msg = messages[1]['content']

                # Ekstrakcja kontekstu i pytania
                if 'Kontekst:' in user_msg and 'Pytanie:' in user_msg:
                    raw_ctx = user_msg.split('Pytanie:')[0]
                    ctx_text = raw_ctx.replace('Kontekst:', '', 1).strip().lower()
                    question_text = user_msg.split('Pytanie:')[-1].strip().lower()
                else:
                    processed_data.append(item)
                    continue

                # 1. DOWNSAMPLING (Redukcja duplikatów kontekstu)
                if ctx_text not in context_counter:
                    context_counter[ctx_text] = 0
                
                if context_counter[ctx_text] >= MAX_QA_PER_CONTEXT:
                    stats["downsampled_dropped"] += 1
                    continue # Pomijamy nadmiarowe próbki dla tego samego kontekstu
                
                context_counter[ctx_text] += 1

                # 2. DETEKCJA HALUCYNACJI -> ZAMIANA NA NEGATIVE EXAMPLE
                q_keywords = set(w.strip('?.,!():;"\'') for w in question_text.split() if len(w) > 4)
                found = sum(1 for w in q_keywords if w in ctx_text)
                ratio = found / len(q_keywords) if q_keywords else 1
                
                is_negative = False
                if ratio < MISMATCH_THRESHOLD:
                    # Traktujemy to jako wymuszony Negative Example
                    assistant_msg = "Brak takich informacji w dostarczonym kontekście."
                    is_negative = True
                    stats["negative_examples"] += 1
                
                # 3. CZYSZCZENIE STYLU (tylko dla normalnych odpowiedzi)
                if not is_negative:
                    original_ans = assistant_msg
                    assistant_msg = clean_answer(assistant_msg)
                    if assistant_msg != original_ans:
                        stats["cleaned_slop"] += 1

                # 4. DODANIE ROLI SYSTEM WTŁACZAJĄCEJ REGUŁY
                # Rekonstrukcja messages
                new_messages = [
                    SYSTEM_PROMPT,
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg}
                ]
                
                processed_data.append({"messages": new_messages})

        # Zapis i logowanie
        with open(output_path, 'w', encoding='utf-8') as f:
            for d in processed_data:
                f.write(json.dumps(d, ensure_ascii=False) + '\n')
        
        print(f"  Gotowe! Utworzono: {output_name}")
        print(f"  - Załadowano próbek: {stats['total']}")
        print(f"  - Odrzucono (limit kontekstów): {stats['downsampled_dropped']}")
        print(f"  - Skonwertowano na 'Nie wiem': {stats['negative_examples']}")
        print(f"  - Wyczyszczono z korpomowy: {stats['cleaned_slop']}")
        print(f"  - Wynikowy rozmiar datasetu: {len(processed_data)}")

if __name__ == "__main__":
    process_datasets()
