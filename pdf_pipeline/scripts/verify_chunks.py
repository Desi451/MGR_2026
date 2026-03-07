import os
import re

OUTPUT_DIR = 'D:/2026_MGR/pdf_pipeline/output'

for filename in sorted(os.listdir(OUTPUT_DIR)):
    if not filename.endswith('.txt'):
        continue
    
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Wyciągnij chunki: tekst między nagłówkiem a stopką
    chunks = re.findall(
        r'=============== STRONA (\d+), CZĘŚĆ (\d+/\d+) ===============\s*\n\n(.*?)\n\n=============== KONIEC CZĘŚCI ===============',
        content, re.DOTALL
    )
    
    issues = []
    for page, part, text in chunks:
        text = text.strip()
        if not text:
            continue
        last_char = text[-1]
        if last_char not in '.!?)':
            # Pokaż ostatnie 80 znaków dla kontekstu
            tail = text[-80:] if len(text) > 80 else text
            issues.append(f"  STRONA {page}, CZĘŚĆ {part} — kończy się na: '{last_char}' -> ...{tail}")
    
    print(f"\n{'='*60}")
    print(f"{filename}: {len(chunks)} chunków, {len(issues)} problemów")
    print(f"{'='*60}")
    if issues:
        for issue in issues[:20]:  # max 20 wyświetl
            print(issue)
        if len(issues) > 20:
            print(f"  ... i jeszcze {len(issues) - 20} więcej")
    else:
        print("  ✅ Wszystkie chunki kończą się poprawnie!")
