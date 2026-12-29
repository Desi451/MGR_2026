import json
import os
import re
import sys

if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

BASE_DIR = os.path.dirname(__file__)
REQUIREMENTS_DIR = os.path.join(BASE_DIR, 'output')

FILES = ['req_opieka_v2.json', 'req_rynek.json', 'req_uokik.json']

BANNED_PATTERNS = [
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
    print(f"PURITY AUDIT: {filename}")
    print(f"   Path: {filepath}")
    print("=" * 60)
    
    if not os.path.exists(filepath):
        print(f"File does not exist: {filepath}")
        print("\n")
        return
        
    with open(filepath, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"JSON loading error: {e}")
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
        for pattern in BANNED_PATTERNS:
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
    
    print(f"GENERAL STATISTICS:")
    print(f"   Number of user stories          : {total_stories}")
    print(f"   Number of acceptance criteria   : {total_criteria}")
    print(f"   Average criteria per story      : {avg_criteria:.2f} (recommended: ≥ 3.0)")
    print("-" * 60)
    
    if leaks:
        print(f"TECHNOLOGY LEAKS DETECTED ({len(leaks)} requirements contain errors):")
        for leak in leaks:
            print(f"   [Requirement #{leak['index']}]")
            print(f"   Story: {leak['story']}")
            print(f"   Detected technologies: {', '.join(leak['technologies']).upper()}")
            print("-" * 40)
    else:
        print("SUCCESS: Requirements are 100% technology-agnostic!")
        
    print("\n")


def main():
    files_to_audit = FILES
    if len(sys.argv) > 1:
        files_to_audit = [f"req_{sys.argv[1]}.json"]
        
    for file_name in files_to_audit:
        filepath = os.path.join(REQUIREMENTS_DIR, file_name)
        audit_file(filepath)

if __name__ == "__main__":
    main()
