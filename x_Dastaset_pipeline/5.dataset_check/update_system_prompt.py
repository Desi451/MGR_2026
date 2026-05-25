import json
import argparse
import os

def update_system_prompt(input_file, output_file, new_prompt):
    updated_lines = []
    
    print(f"Czytanie pliku wejściowego: {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                data = json.loads(line)
                
                # Zmiana system promptu
                for msg in data.get("messages", []):
                    if msg.get("role") == "system":
                        msg["content"] = new_prompt
                        break
                
                updated_lines.append(json.dumps(data, ensure_ascii=False))
    except Exception as e:
        print(f"Wystąpił błąd podczas odczytu pliku: {e}")
        return

    print(f"Zapisywanie zaktualizowanych danych do: {output_file}...")
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for updated_line in updated_lines:
                f.write(updated_line + '\n')
                
        print(f"Gotowe! Pomyślnie zaktualizowano system prompt w {len(updated_lines)} rekordach.")
    except Exception as e:
        print(f"Wystąpił błąd podczas zapisu pliku: {e}")

def main():
    parser = argparse.ArgumentParser(description="Aktualizuje system prompt w plikach JSONL (ChatML).")
    parser.add_argument("--input", type=str, required=True, help="Ścieżka do wejściowego pliku JSONL")
    parser.add_argument("--output", type=str, help="Ścieżka do wyjściowego pliku (jeśli nie podano, nadpisze plik wejściowy)")
    parser.add_argument("--prompt", type=str, required=True, help="Nowa treść system promptu")
    
    args = parser.parse_args()
    
    out_file = args.output if args.output else args.input
    
    if not os.path.exists(args.input):
        print(f"Błąd: Plik wejściowy '{args.input}' nie istnieje.")
        return
        
    update_system_prompt(args.input, out_file, args.prompt)

if __name__ == "__main__":
    main()
