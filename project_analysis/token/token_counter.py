import os
import json

# Ścieżki
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATASETS_DIR = os.path.join(BASE_DIR, 'requirement_pipeline', 'datasets')
REPORT_FILE = os.path.join(os.path.dirname(__file__), 'token_report.txt')

def count_tokens_in_file(file_path):
    """
    Odczytuje plik JSONL i zlicza tokeny we wszystkich wiadomościach.
    Używa uniwersalnego przelicznika dla modeli Llama/Mistral, dla których
    przyjmuje się średnio, że 1 token to ok. 3.5 do 4 znaków dla języka polskiego.
    Przyjmujemy 3.5 znaku na token, ponieważ polski język często zużywa minimalnie więcej 
    tokenów na słowo niż język angielski.
    """
    total_tokens = 0
    messages_count = 0
    max_tokens_in_line = 0
    CHARS_PER_TOKEN = 3.5
    LINES_OVER_400 = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    messages = data.get("messages", [])
                    messages_count += 1
                    
                    line_tokens = 0
                    for msg in messages:
                        content = msg.get("content", "")
                        # Prosta estymacja: dzielimy liczbę znaków przez średnią długość tokena
                        line_tokens += len(content) / CHARS_PER_TOKEN
                    
                    total_tokens += line_tokens
                    
                    if line_tokens > max_tokens_in_line:
                        max_tokens_in_line = line_tokens
                        
                    if line_tokens > 400:
                        LINES_OVER_400.append(line_idx)
                        
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"Błąd podczas czytania pliku {file_path}: {e}")
        return 0, 0, 0, []
        
    return int(total_tokens), messages_count, int(max_tokens_in_line), LINES_OVER_400

def main():
    if not os.path.exists(DATASETS_DIR):
        print(f"Katalog z datasetami nie istnieje: {DATASETS_DIR}")
        return

    print("Rozpoczynam estymację tokenów (przelicznik uniwersalny dla Llama/Mistral)...")
    
    raport_lines = [
        "RAPORT: ZLICZANIE I ESTYMACJA TOKENÓW W ZBIORACH DANYCH (JSONL)",
        "Uwaga: Użyto uniwersalnego szacowania (1 token ≈ 3.5 znaku), które dobrze",
        "oddaje zużycie tokenów w j. polskim przez modele oparte o LPE/BPE (Llama/Mistral/EuroLLM).",
        "=" * 70,
        ""
    ]
    
    total_all_tokens = 0
    total_all_samples = 0
    
    has_files = False
    
    # Przeszukujemy rekursywnie katalog datasets w poszukiwaniu plików .jsonl
    for root, _, files in os.walk(DATASETS_DIR):
        for file in files:
            if file.endswith('.jsonl'):
                has_files = True
                file_path = os.path.join(root, file)
                rel_path = os.path.relpath(file_path, BASE_DIR)
                
                print(f"Przetwarzam: {file}")
                tokens, samples, max_tokens, lines_over_400 = count_tokens_in_file(file_path)
                
                total_all_tokens += tokens
                total_all_samples += samples
                
                raport_lines.append(f"Plik: {rel_path}")
                raport_lines.append(f"- Liczba próbek (par QA): {samples}")
                raport_lines.append(f"- Przybliżona liczba tokenów: {tokens:,}".replace(',', ' '))
                raport_lines.append(f"- Max długość tokenów w 1 próbce (instrukcja + odpowiedź): {max_tokens:,}".replace(',', ' '))
                if lines_over_400:
                    lines_str = ", ".join(map(str, lines_over_400))
                    raport_lines.append(f"- UWAGA: Próbki przekraczające 400 tokenów (linijki): {lines_str}")
                else:
                    raport_lines.append("- UWAGA: Żadna próbka nie przekracza 400 tokenów.")
                raport_lines.append("-" * 70)

    if not has_files:
        print("Nie znaleziono plików .jsonl w katalogu.")
        return

    raport_lines.append("")
    raport_lines.append(f"PODSUMOWANIE CAŁKOWITE:")
    raport_lines.append(f"Łączna liczba próbek: {total_all_samples}")
    raport_lines.append(f"Łączna liczba tokenów we wszystkich plikach: {total_all_tokens:,}".replace(',', ' '))
    
    # Zapisz raport
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write("\n".join(raport_lines))
        
    print(f"\nGotowe! Najdłuższa linijka uwzględniona. Raport został zapisany w:\n{REPORT_FILE}")

if __name__ == "__main__":
    main()
