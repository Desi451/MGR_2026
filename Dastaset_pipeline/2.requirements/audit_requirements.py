import json
import os
import re
import sys

if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

KATALOG_BAZOWY = os.path.dirname(__file__)
REQUIREMENTS_DIR = os.path.join(KATALOG_BAZOWY, 'output')

PLIKI = ['req_opieka_v2.json', 'req_rynek.json', 'req_uokik.json']

ZABRONIONE = [
    r"jwt", 
    r"oauth", 
    r"react", 
    r"html\d?", 
    r"css\d?", 
    r"postgres", 
    r"mysql", 
    r"redis",
    r"google\s+analytics", 
    r"analytics",
    r"search\s+console", 
    r"opengraph", 
    r"open\s+graph",
    r"snippets",
    r"ldap", 
    r"active\s+directory", 
    r"rest\s+api", 
    r"webhook",
    r"angular",
    r"vue",
    r"bootstrap",
    r"firebase",
    r"mongodb",
    r"nosql"
]

def audit_file(filepath):
    filename = os.path.basename(filepath)
    print("=" * 60)
    print(f"AUDYT CZYSTOŚCI: {filename}")
    print(f"   Ścieżka: {filepath}")
    print("=" * 60)
    
    if not os.path.exists(filepath):
        print(f"Plik nie istnieje: {filepath}")
        print("\n")
        return
        
    with open(filepath, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Błąd wczytywania JSON: {e}")
            print("\n")
            return
            
    total_stories = len(data)
    total_criteria = 0
    leaks = []
    
    for idx, item in enumerate(data):
        story = item.get("historia_uzytkownika", "")
        criteria = item.get("kryteria_akceptacji", [])
        total_criteria += len(criteria)
        
        full_text = (story + " " + " ".join(criteria)).lower()
        
        item_leaks = []
        for pattern in ZABRONIONE:
            matches = re.findall(pattern, full_text)
            if matches:
                item_leaks.extend(set(matches))
                
        if item_leaks:
            leaks.append({
                "index": idx + 1,
                "story": story,
                "technologies": list(set(item_leaks))
            })
            
    avg_criteria = total_criteria / total_stories if total_stories > 0 else 0
    
    print(f"OGÓLNE STATYSTYKI:")
    print(f"   Liczba historyjek użytkownika   : {total_stories}")
    print(f"   Liczba kryteriów akceptacji     : {total_criteria}")
    print(f"   Średnia liczba kryteriów / story: {avg_criteria:.2f} (zalecane: ≥ 3.0)")
    print("-" * 60)
    
    if leaks:
        print(f"WYKRYTO WYCIEKI TECHNOLOGICZNE ({len(leaks)} wymagań zawiera błędy):")
        for leak in leaks:
            print(f"   [Wymaganie #{leak['index']}]")
            print(f"   Story: {leak['story']}")
            print(f"   Wykryte technologie: {', '.join(leak['technologies']).upper()}")
            print("-" * 40)
    else:
        print("SUKCES: Wymagania są w 100% agnostyczne technologicznie!")
        
    print("\n")


def main():
    pliki_do_audytu = PLIKI
    if len(sys.argv) > 1:
        pliki_do_audytu = [f"req_{sys.argv[1]}.json"]
        
    for plik in pliki_do_audytu:
        filepath = os.path.join(REQUIREMENTS_DIR, plik)
        audit_file(filepath)

if __name__ == "__main__":
    main()
