import os
import json
import time
import argparse
from cerebras.cloud.sdk import Cerebras

# --- KONFIGURACJA (edytuj ręcznie ścieżki i zakresy poniżej) ---
DEFAULT_INPUT_FILE = "D:/MGR_2026/datasets/datasets_train/dataset_rynek_final_req.jsonl"
DEFAULT_OUTPUT_FILE = "D:/MGR_2026/datasets/datasets_train/rynek/dataset_rynek_req_cleaned.jsonl"
DEFAULT_START_LINE = 1
DEFAULT_END_LINE = 500
DEFAULT_MODEL = "gpt-oss-120b"
DEFAULT_API_KEY = "csk-frvwjpwcpvttdxpkwevhpjjctkf88fe9yhm4mecv6jtmy82d"
# ----------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Czyszczenie / Filtrowanie Datasetu przy pomocy modelu ML z API Cerebras.")
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT_FILE, help="Ścieżka do źródłowego pliku jsonl")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT_FILE, help="Ścieżka docelowa dla przefiltrowanego wariantu jsonl")
    parser.add_argument("--start", type=int, default=DEFAULT_START_LINE, help="Linia początkowa")
    parser.add_argument("--end", type=int, default=DEFAULT_END_LINE, help="Linia końcowa")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model z Cerebras API")
    parser.add_argument("--api-key", default=os.getenv("CEREBRAS_API_KEY", DEFAULT_API_KEY), help="Klucz API Cerebras (najlepiej w zmiennej ENV)")
    parser.add_argument("--delay", type=float, default=3.0, help="Opóźnienie w sekundach")
    args = parser.parse_args()

    if not args.api_key:
        print("❗️ BŁĄD: Proszę ustawić swój klucz API w zmiennej środowiskowej CEREBRAS_API_KEY lub flagą --api-key.")
        return

    # Inicjalizacja oficjalnego klienta
    client = Cerebras(api_key=args.api_key)

    records_processed, records_saved, lines_in_range = 0, 0, 0

    try:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        if os.path.exists(args.output):
            print(f"✅ Plik wyjściowy '{args.output}' już istnieje. Nowe pozytywne rekordy zostaną do niego DOPISANE.")

        with open(args.input, 'r', encoding='utf-8') as infile, \
             open(args.output, 'a', encoding='utf-8') as outfile:

            print(f"\n🚀 Przetwarzanie: {args.input}")
            print(f"Liniami: od {args.start} do {args.end}")

            for i, line in enumerate(infile, 1):
                if not (args.start <= i <= args.end):
                    if i > args.end and args.end != float('inf'):
                        break 
                    continue 

                lines_in_range += 1
                line = line.strip()
                if not line:
                    continue

                try:
                    record_data = json.loads(line)
                    formatted_record = json.dumps(record_data, indent=2, ensure_ascii=False)
                except json.JSONDecodeError:
                    print(f"❗️ Linia {i}: Błąd formatu JSON. Pomijam.")
                    continue

                records_processed += 1

                prompt_content = (
                    f"Przeanalizuj poniższy rekord JSON. Czy ten rekord jest poprawnie sformatowaną, merytoryczną rozmową (pytanie-odpowiedź) "
                    f"do finetuningu modelu językowego RAG? Odpowiedz TYLKO słowem 'tak' lub 'nie'.\n\n"
                    f"Rekord:\n```json\n{formatted_record}\n```"
                )
                
                try:
                    response = client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": prompt_content}],
                        max_tokens=5,
                        temperature=0.0
                    )
                    
                    response_text = response.choices[0].message.content.strip().lower()

                    if 'tak' in response_text:
                        outfile.write(line + '\n')
                        records_saved += 1
                        print(f"Linia {i}: ✅ ZAAKCEPTOWANA i zapisana.")
                    else:
                        print(f"Linia {i}: ❌ ODRZUCONA (Odpowiedź: '{response_text}')")
                    
                    time.sleep(args.delay)

                except Exception as e:
                    print(f"❗️ Błąd z SDK Cerebras dla linii {i}: {str(e)}")

    except FileNotFoundError:
        print(f"❗️ BŁĄD KRYTYCZNY: Nie znaleziono pliku wejściowego '{args.input}'.")
    except Exception as e:
        print(f"❗️ Wystąpił nieoczekiwany błąd: {str(e)}")
    finally:
        print("\n--- Podsumowanie ---")
        print(f"Zeskanowano linii w podanym zakresie: {lines_in_range}")
        print(f"Poprawnie zdekodowano JSONów: {records_processed}")
        print(f"Dopisano czystych rekordów do wyjścia: {records_saved}")
        print("✅ Zakończono.")

if __name__ == "__main__":
    main()