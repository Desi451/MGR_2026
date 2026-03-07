import json
import re
import os # type: ignore
from tqdm import tqdm

# --- KONFIGURACJA ---
# Ustaw ścieżkę do pliku wejściowego (jedyne, wszechstronne źródło prawdy)
INPUT_FILE = os.path.join(os.path.dirname(__file__), '..', 'qa_data', 'dataset_rynek.txt')

# Ustaw ścieżki do plików wyjściowych (każdy wideo w osobnym folderze)
OUTPUT_JSONL_FILE = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'jsonl', 'dataset_rynek.jsonl')
OUTPUT_JSONL_CTX_FILE = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'jsonl_with_context', 'dataset_rynek_with_req.jsonl')
OUTPUT_TXT_FILE = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'txt', 'dataset_rynek_cleaned.txt')

# Dodatkowy tekst, który zostanie dołączony na końcu każdego pytania.
# Możesz go łatwo zmienić w tym miejscu.
QUESTION_SUFFIX = ""

# Słowo kluczowe. Jeśli to słowo (ignorując wielkość liter) występuje już w pytaniu,
# sufiks (QUESTION_SUFFIX) NIE zostanie dodany.
KEY_WORD = ""


# --- GŁÓWNA FUNKCJA PRZETWARZAJĄCA ---

def process_qa_file(input_path, output_jsonl_path, output_jsonl_ctx_path, output_txt_path):
    """
    Główna funkcja, która odczytuje plik tekstowy z parami Pytanie-Odpowiedź i kontekstami,
    przetwarza je, czyści, a następnie zapisuje wyniki w trzech formatach:
    JSONL bez kontekstu, JSONL z kontekstem oraz TXT dla czytelności.
    """
    # Sprawdzenie, czy plik wejściowy istnieje
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
        print(f"Pomyślnie wczytano plik: '{input_path}'")
    except FileNotFoundError:
        print(f"BŁĄD: Plik wejściowy '{input_path}' nie został znaleziony.")
        return

    # Utworzenie katalogów wyjściowych, jeśli nie istnieją
    os.makedirs(os.path.dirname(output_jsonl_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_jsonl_ctx_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)

    print("Rozpoczynam przetwarzanie i czyszczenie danych...")

    # Krok 1: Podział całego tekstu na bloki na podstawie separatora '---'
    # To jest bardziej niezawodne niż dzielenie po nowej linii z '---'
    blocks = re.split(r'\n---\n', content)

    processed_pairs = []
    original_blocks_count = 0

    # Krok 2: Iteracja przez bloki z paskiem postępu (tqdm)
    for block in tqdm(blocks, desc="Przetwarzanie bloków"):
        block = block.strip()
        if not block:
            continue
        
        original_blocks_count += 1

        # Krok 3: Ekstrakcja kontekstu (jeśli istnieje)
        context_match = re.search(r'Kontekst:\s*(.*?)(?=Pytanie:|$)', block, re.DOTALL)
        block_context = context_match.group(1).strip() if context_match else ""

        # Krok 4: Znalezienie wszystkich par Pytanie-Odpowiedź w jednym bloku
        qa_pairs = re.findall(r'Pytanie:\s*(.*?)\s*Odpowiedź:\s*(.*?)(?=\s*Pytanie:|$)', block, re.DOTALL)

        if not qa_pairs:
            print(f"\n[OSTRZEŻENIE] Pomijam blok o niestandardowym formacie:\n{block[:100]}...")
            continue

        # Krok 4: Przetwarzanie każdej znalezionej pary w bloku
        for question, answer in qa_pairs:
            # Czyszczenie pytania i odpowiedzi z białych znaków
            clean_question = question.strip()
            
            # Usuwanie potencjalnych artefaktów z odpowiedzi, np. numeracji pytań
            temp_answer = re.sub(r'^\s*\*\*Pytanie\s*\d+:\*\*\s*', '', answer.strip(), flags=re.IGNORECASE)
            clean_answer = temp_answer.strip()

            # Dodajemy do listy tylko jeśli obie części (pytanie i odpowiedź) nie są puste
            if clean_question and clean_answer:
                # Domyślnie używamy oryginalnego, czystego pytania
                modified_question = clean_question
                
                # Sprawdź, czy słowo kluczowe (ignorując wielkość liter) NIE występuje w pytaniu
                if KEY_WORD.lower() not in clean_question.lower():
                    # Jeśli nie występuje, dodaj sufiks
                    modified_question = f"{clean_question}{QUESTION_SUFFIX}"

                processed_pairs.append({
                    "context": block_context,
                    "question": modified_question,
                    "answer": clean_answer
                })

    # Krok 5: Zapisywanie przetworzonych danych do plików wyjściowych
    
    # Zapis do pliku JSONL (bez kontekstu - standardowy Q&A)
    try:
        with open(output_jsonl_path, 'w', encoding='utf-8') as f_jsonl:
            for pair in processed_pairs:
                json_obj = {
                    "messages": [
                        {"role": "user", "content": pair["question"]},
                        {"role": "assistant", "content": pair["answer"]}
                    ]
                }
                f_jsonl.write(json.dumps(json_obj, ensure_ascii=False) + '\n')
        print(f"\n✅ Pomyślnie zapisano {len(processed_pairs)} par P-O do pliku JSONL (bez req): {output_jsonl_path}")
    except IOError as e:
        print(f"\nBŁĄD: Nie można zapisać do pliku JSONL '{output_jsonl_path}'. Powód: {e}")

    # Zapis do pliku JSONL z kontekstem w prompcie
    try:
        with open(output_jsonl_ctx_path, 'w', encoding='utf-8') as f_jsonl_ctx:
            for pair in processed_pairs:
                # Jeśli jest kontekst, osadzamy go w instrukcji
                content_with_ctx = pair["question"]
                if pair["context"]:
                    content_with_ctx = (
                        f"Na podstawie poniższego kontekstu, odpowiedz na pytanie.\n\n"
                        f"Kontekst:\n{pair['context']}\n\n"
                        f"Pytanie: {pair['question']}"
                    )
                
                json_obj = {
                    "messages": [
                        {"role": "user", "content": content_with_ctx},
                        {"role": "assistant", "content": pair["answer"]}
                    ]
                }
                f_jsonl_ctx.write(json.dumps(json_obj, ensure_ascii=False) + '\n')
        print(f"✅ Pomyślnie zapisano {len(processed_pairs)} par P-O do pliku JSONL (z req): {output_jsonl_ctx_path}")
    except IOError as e:
        print(f"\nBŁĄD: Nie można zapisać do pliku JSONL z kontekstem '{output_jsonl_ctx_path}'. Powód: {e}")


    # Zapis do pliku TXT
    try:
        with open(output_txt_path, 'w', encoding='utf-8') as f_txt:
            for i, pair in enumerate(processed_pairs):
                f_txt.write(f"Pytanie: {pair['question']}\n")
                f_txt.write(f"Odpowiedź: {pair['answer']}\n")
                # Dodaj separator, ale nie po ostatnim wpisie
                if i < len(processed_pairs) - 1:
                    f_txt.write("---\n")
        print(f"✅ Pomyślnie zapisano {len(processed_pairs)} par P-O do pliku TXT: {output_txt_path}")
    except IOError as e:
        print(f"\nBŁĄD: Nie można zapisać do pliku TXT '{output_txt_path}'. Powód: {e}")


    # Podsumowanie
    print("\n--- PODSUMOWANIE ---")
    print(f"Przeanalizowano bloków z pliku wejściowego: {original_blocks_count}")
    print(f"Wygenerowano poprawnych par Pytanie-Odpowiedź: {len(processed_pairs)}")
    print("Przetwarzanie zakończone pomyślnie!")


# --- URUCHOMIENIE SKRYPTU ---

if __name__ == "__main__":
    process_qa_file(INPUT_FILE, OUTPUT_JSONL_FILE, OUTPUT_JSONL_CTX_FILE, OUTPUT_TXT_FILE)
