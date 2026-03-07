import os
import re
import time
from tqdm import tqdm # type: ignore
from openai import OpenAI 
from dotenv import load_dotenv # type: ignore

# --- Konfiguracja ---
# Wczytanie zmiennych środowiskowych z pliku .env
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '..', '.env'))

API_KEY = os.getenv("OPENAI_API_KEY", "")
#PLIK_WEJSCIOWY_TXT = os.path.join(os.path.dirname(__file__), '..', '..', 'pdf_pipeline', 'output', 'opieka.txt')
PLIK_WEJSCIOWY_TXT = os.path.join(os.path.dirname(__file__), '..', '..', 'pdf_pipeline', 'output', 'rynek.txt')
#PLIK_WEJSCIOWY_TXT = os.path.join(os.path.dirname(__file__), '..', '..', 'pdf_pipeline', 'output', 'uokik.txt')
#PLIK_WYNIKOWY = os.path.join(os.path.dirname(__file__), '..', 'requirements', 'req_opieka.txt')
PLIK_WYNIKOWY = os.path.join(os.path.dirname(__file__), '..', 'requirements', 'req_rynek.txt')
#PLIK_WYNIKOWY = os.path.join(os.path.dirname(__file__), '..', 'requirements', 'req_uokik.txt')

NAZWA_MODELU = os.getenv("OPENAI_MODEL_NAME", "")

def pobierz_fragmenty_z_txt(sciezka_pliku):
    if not os.path.exists(sciezka_pliku):
        print(f"BŁĄD: Plik '{sciezka_pliku}' nie został znaleziony.")
        return []

    print(f"Przetwarzam plik tekstowy: {sciezka_pliku}")
    with open(sciezka_pliku, 'r', encoding='utf-8') as f:
        tresc = f.read()

    czesci = tresc.split('=============== KONIEC CZĘŚCI ===============')
    
    wszystkie_oczyszczone_fragmenty = []
    wzorzec_zrodla = re.compile(r'<źródło>.*?</źródło>', re.DOTALL)
    
    for czesc in tqdm(czesci, desc="Czyszczenie fragmentów tekstu"):
        oczyszczona_czesc = re.sub(r'=============== STRONA.*===============', '', czesc)
        oczyszczona_czesc = wzorzec_zrodla.sub('', oczyszczona_czesc)
        
        oczyszczona_czesc = oczyszczona_czesc.replace('\n', ' ').strip()
        oczyszczona_czesc = re.sub(r'\s+', ' ', oczyszczona_czesc)
        
        if oczyszczona_czesc:
            wszystkie_oczyszczone_fragmenty.append(oczyszczona_czesc)
            
    return wszystkie_oczyszczone_fragmenty

def stworz_prompt_generujacy(fragment_tekstu):
    return f"""
Twoje zadanie: Na podstawie poniższego fragmentu dokumentacji stwórz listę profesjonalnych wymagań funkcjonalnych.

### KLUCZOWE ZASADY:

1. Język:
   - Cała odpowiedź MUSI być wyłącznie w języku polskim.
   - NIE UŻYWAJ żadnych angielskich słów ani zwrotów (np. Given, When, Then, user story, acceptance criteria).
   - Zamiast Given/When/Then stosuj polskie odpowiedniki: Mając / Gdy / Wtedy.

2. Format wyjściowy:
   - Zwróć wyłącznie poprawną listę JSON `[...]`.
   - Nie dodawaj żadnego tekstu przed ani po JSON.
   - Nie używaj znaczników Markdown.
   - Nie stosuj przecinków po ostatnim elemencie.
   - Każdy obiekt musi zawierać klucze:
     - "user_story"
     - "acceptance_criteria"

3. Historia użytkownika:
   - Musi mieć strukturę:
     "Jako [rola], chcę [funkcjonalność], aby [wartość biznesowa]."
   - Jedno wymaganie = jedna funkcjonalność.
   - Poziom: funkcjonalny (biznesowy), bez szczegółów technicznych.

4. Kryteria akceptacji:
   - Muszą być testowalne i jednoznaczne.
   - Każde kryterium w formacie: "Mając [kontekst], Gdy [akcja], Wtedy [oczekiwany rezultat]."
   - Każda historia użytkownika musi mieć minimum 3 rozbudowane kryteria akceptacji.
   - Kryteria powinny być szczegółowe i precyzyjne — opisuj konkretne zachowania systemu, warunki brzegowe i oczekiwane rezultaty.
   - Unikaj ogólników typu „system działa poprawnie" — podawaj konkretne, mierzalne efekty.

5. Zakres:
   - Twórz wyłącznie wymagania wynikające bezpośrednio z tekstu.
   - Możesz doprecyzować oczywiste kryteria i rozwinąć je o logiczne szczegóły spójne z kontekstem.
   - Nie wymyślaj nowych funkcji.
   - Ignoruj wymagania niefunkcjonalne.

6. Jeśli brak danych – zwróć pustą listę `[]`.

### Przykład oczekiwanego formatu:
```json
[
  {{
    "historia_uzytkownika": "Jako administrator portalu, chcę mieć możliwość zarządzania użytkownikami systemu, aby kontrolować dostęp do poszczególnych funkcji.",
    "kryteria_akceptacji": [
      "Mając dostęp do panelu administracyjnego, Gdy przejdę do sekcji zarządzania użytkownikami, Wtedy zobaczę listę wszystkich zarejestrowanych użytkowników z ich rolami i datą ostatniego logowania.",
      "Mając uprawnienia administratora, Gdy dodam nowego użytkownika i przypiszę mu rolę, Wtedy użytkownik otrzyma powiadomienie e-mail z danymi do logowania oraz będzie miał dostęp wyłącznie do funkcji przypisanych do jego roli.",
      "Mając panel administracyjny otwarty, Gdy dezaktywuję konto użytkownika, Wtedy użytkownik natychmiast traci dostęp do systemu, a jego aktywne sesje zostają zakończone."
    ]
  }}
]
```

### Fragment do analizy:
>>>
{fragment_tekstu}
>>>

### Odpowiedź (wyłącznie poprawny JSON, tylko po polsku):
"""

def generuj_qa_z_fragmentu(klient, fragment_tekstu):
    """Wysyła zapytanie do API OpenAI i zwraca wygenerowane pary Pytanie-Odpowiedź."""
    prompt_systemowy = "Jesteś ekspertem od inżynierii oprogramowania, specjalizujesz się w tworzeniu wymagań funkcjonalnych. Odpowiadasz wyłącznie w języku polskim — nie używasz żadnych angielskich słów ani zwrotów."

    for proba in range(3):
        try:
            odpowiedz = klient.chat.completions.create(
                model=NAZWA_MODELU,
                messages=[
                    {"role": "system", "content": prompt_systemowy},
                    {"role": "user", "content": stworz_prompt_generujacy(fragment_tekstu)}
                ],
                #temperature=0.6
            )
            return odpowiedz.choices[0].message.content
        except Exception as e:
            print(f"[BŁĄD API] {e}")
            if proba < 2:
                print("Ponawiam próbę za 20 sekund...")
                time.sleep(20)
    return None

# === GŁÓWNY SKRYPT ===

def main():
    """Główna funkcja uruchamiająca skrypt."""
    if not API_KEY:
        print("❌ Proszę wprowadzić swój klucz API w zmiennej API_KEY.")
        return

    klient = OpenAI(api_key=API_KEY)
    fragmenty = pobierz_fragmenty_z_txt(PLIK_WEJSCIOWY_TXT)
    
    if not fragmenty:
        print("Nie znaleziono żadnych fragmentów tekstu do przetworzenia. Zamykanie programu.")
        return
        
    print(f"\n📄 Znaleziono {len(fragmenty)} fragmentów do przetworzenia.\n")

    with open(PLIK_WYNIKOWY, 'w', encoding='utf-8') as f_out:
        for fragment in tqdm(fragmenty, desc="Generowanie par Pytanie-Odpowiedź"):
            wynik = generuj_qa_z_fragmentu(klient, fragment)
            if wynik:
                f_out.write(wynik.strip() + "\n---\n")
                f_out.flush()
            time.sleep(2)  # Małe opóźnienie, aby uniknąć przekroczenia limitów zapytań

    print(f"\n✅ Gotowe! Dane zapisano do: {PLIK_WYNIKOWY}")

if __name__ == "__main__":
    main()