import json
import os
import re
import time
from tqdm import tqdm # type: ignore
from openai import OpenAI # type: ignore
from dotenv import load_dotenv

# --- Konfiguracja ---
# Wczytanie zmiennych środowiskowych z pliku .env
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '..', '.env'))

API_KEY = os.getenv("OPENAI_API_KEY", "")

#PLIK_WEJSCIOWY_JSON = os.path.join(os.path.dirname(__file__), '..', 'requirements', 'req_opieka.json')
#PLIK_WEJSCIOWY_JSON = os.path.join(os.path.dirname(__file__), '..', 'requirements', 'req_rynek.json')
PLIK_WEJSCIOWY_JSON = os.path.join(os.path.dirname(__file__), '..', 'requirements', 'req_uokik.json')

DATASETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'qa_data')

#PLIK_WYNIKOWY_QA = os.path.join(DATASETS_DIR, 'dataset_opieka.txt')
#PLIK_WYNIKOWY_QA = os.path.join(DATASETS_DIR, 'dataset_rynek.txt')
PLIK_WYNIKOWY_QA = os.path.join(DATASETS_DIR, 'dataset_uokik.txt')

NAZWA_MODELU = os.getenv("OPENAI_MODEL_NAME", "")

def pobierz_fragmenty_z_json(sciezka_pliku):
    """
    Wczytuje i przetwarza plik JSON zawierający historyjki użytkownika i kryteria akceptacji.
    Każde kryterium akceptacji jest łączone z historyjką użytkownika w osobny fragment,
    co pozwala na bardziej precyzyjne generowanie par QA.

    Args:
        sciezka_pliku (str): Ścieżka do pliku JSON.

    Returns:
        list: Lista fragmentów tekstowych, gdzie każdy fragment to połączona
              historyjka użytkownika z jednym kryterium akceptacji.
    """
    if not os.path.exists(sciezka_pliku):
        print(f"BŁĄD: Plik '{sciezka_pliku}' nie został znaleziony.")
        return []

    print(f"Przetwarzam plik JSON: {sciezka_pliku}")
    
    try:
        with open(sciezka_pliku, 'r', encoding='utf-8') as f:
            dane = json.load(f)
    except json.JSONDecodeError:
        print(f"BŁĄD: Plik '{sciezka_pliku}' nie jest poprawnym plikiem JSON.")
        return []

    wszystkie_fragmenty = []
    
    # Przetwarzanie każdego obiektu (historyjki) w pliku JSON
    for item in tqdm(dane, desc="Przetwarzanie historyjek użytkownika"):
        user_story = item.get("historia_uzytkownika", "")
        acceptance_criteria = item.get("kryteria_akceptacji", [])
        
        if not user_story or not acceptance_criteria:
            continue
            
        # Tworzenie osobnego fragmentu dla każdego kryterium akceptacji
        for kryterium in acceptance_criteria:
            fragment = f"Historyjka użytkownika: {user_story}\nKryterium akceptacji: {kryterium}"
            wszystkie_fragmenty.append(fragment)
            
    return wszystkie_fragmenty

def stworz_prompt_generujacy(fragment_tekstu: str) -> str:
    """
    Tworzy zaawansowany prompt, który instruuje LLM, aby działał jak ekspert,
    kreatywnie wzbogacając odpowiedzi o kontekst techniczny w celu stworzenia
    wysokiej jakości danych treningowych.
    Prompt jest dostosowany do pracy z pojedynczym kryterium akceptacji.
    """
    return f"""\
Jesteś kreatywnym inżynierem oprogramowania i ekspertem od tworzenia danych treningowych.
Twoim zadaniem jest stworzenie wartościowego zestawu Pytanie-Odpowiedź (QA) na podstawie dostarczonej historyjki użytkownika i jej kryterium akceptacji.

### ZASADY:
1. **Język:** Odpowiadaj WYŁĄCZNIE w języku polskim.
2. **Wzbogacaj i rozbudowuj:** Nie ograniczaj się do tekstu źródłowego. Twórz odpowiedzi edukacyjne i bogate w kontekst — dodawaj realistyczne informacje techniczne, standardy i nazwy technologii, które pasują do danego zagadnienia.
3. **Różnorodność pytań:** Na podstawie podanego kryterium akceptacji stwórz 2-3 pary QA. Zadawaj pytania otwarte ("Jak...", "Dlaczego..."), zamknięte ("Czy...") oraz dotyczące potencjalnych problemów i ograniczeń.
4. **Format:** Każda para QA musi być DOKŁADNIE w formacie:
Pytanie: [treść pytania]
Odpowiedź: [rozbudowana odpowiedź]
---

### PRZYKŁAD

**Wejście:**
Historyjka użytkownika: Jako administrator portalu, chcę zarządzać użytkownikami systemu, aby kontrolować dostęp do funkcji.
Kryterium akceptacji: Mając dostęp do panelu administracyjnego, Gdy przejdę do sekcji zarządzania, Wtedy zobaczę listę użytkowników z ich rolami.

**Odpowiedź:**
Pytanie: Jakie informacje powinny być widoczne na liście użytkowników w panelu administracyjnym?
Odpowiedź: Lista użytkowników powinna zawierać kluczowe dane identyfikacyjne i operacyjne: imię i nazwisko, adres e-mail, przypisaną rolę (np. administrator, moderator, użytkownik), status konta (aktywne/nieaktywne) oraz datę ostatniego logowania. Warto również uwzględnić mechanizmy filtrowania i sortowania, np. po roli lub statusie, co ułatwia zarządzanie przy dużej liczbie użytkowników. Z punktu widzenia UX, tabela powinna obsługiwać paginację lub wirtualne przewijanie.
---
Pytanie: Czy lista użytkowników powinna obsługiwać mechanizm wyszukiwania?
Odpowiedź: Tak, mechanizm wyszukiwania jest kluczowy dla efektywnego zarządzania użytkownikami. Powinien umożliwiać wyszukiwanie po imieniu, nazwisku, adresie e-mail oraz roli. Warto zaimplementować wyszukiwanie z debounce (np. 300ms opóźnienia) oraz podświetlanie trafień w wynikach. Przy dużej bazie użytkowników warto rozważyć wyszukiwanie po stronie serwera z indeksami na odpowiednich kolumnach.
---

### ZADANIE DO WYKONANIA
**Fragment do analizy:**
{fragment_tekstu}

**Twoja odpowiedź:**
"""

def generuj_qa_z_fragmentu(klient, fragment_tekstu):
    """
    Wysyła zapytanie do API OpenAI i zwraca wygenerowane pary Pytanie-Odpowiedź.
    """
    prompt_systemowy = "Jesteś prompt enginieerem, tworzącym wysokiej jakości dane treningowe do dużych modeli językowych na podstawie wymagań funkcjonalnych aplikacji."

    # Ponawianie próby w razie błędu API
    for proba in range(3):
        try:
            odpowiedz = klient.chat.completions.create(
                model=NAZWA_MODELU,
                messages=[
                    {"role": "system", "content": prompt_systemowy},
                    {"role": "user", "content": stworz_prompt_generujacy(fragment_tekstu)}
                ],
                temperature=0.5 # Niższa temperatura dla bardziej precyzyjnych odpowiedzi
            )
            return odpowiedz.choices[0].message.content
        except Exception as e:
            print(f"\n[BŁĄD API] {e}")
            if proba < 2:
                print("Ponawiam próbę za 20 sekund...")
                time.sleep(20)
    return None

def main():
    """Główna funkcja uruchamiająca skrypt."""
    if not API_KEY:
        print("Blad: Proszę wprowadzić swój klucz API w zmiennej API_KEY.")
        return

    klient = OpenAI(api_key=API_KEY)
    fragmenty = pobierz_fragmenty_z_json(PLIK_WEJSCIOWY_JSON)
    
    if not fragmenty:
        print("Nie znaleziono żadnych fragmentów do przetworzenia. Zamykanie programu.")
        return
        
    print(f"\nZnaleziono {len(fragmenty)} fragmentów do przetworzenia.\n")

    os.makedirs(DATASETS_DIR, exist_ok=True)

    with open(PLIK_WYNIKOWY_QA, 'w', encoding='utf-8') as f_out_qa:
        
        # Pasek postępu dla generowania QA
        for fragment in tqdm(fragmenty, desc="Generowanie par Pytanie-Odpowiedź"):
            wynik_generacji = generuj_qa_z_fragmentu(klient, fragment)
            
            if wynik_generacji:
                oczyszczony_wynik = wynik_generacji.strip()
                
                # Zapamiętujemy wyniki w pliku głównym zachowując kontekst
                pary_qa = [p.strip() for p in oczyszczony_wynik.split('---') if p.strip()]

                for para in pary_qa:
                    # Używamy wyrażenia regularnego do bezpiecznego wyodrębnienia pytania
                    dopasowanie = re.search(r"Pytanie:(.*?)\nOdpowiedź:(.*)", para, re.DOTALL)
                    
                    if dopasowanie:
                        tekst_pytania = dopasowanie.group(1).strip()
                        tekst_odpowiedzi = dopasowanie.group(2).strip()
                        
                        sformatowany_tekst = (
                            f"Na podstawie poniższego kontekstu, odpowiedz na pytanie.\n\n"
                            f"Kontekst:\n{fragment}\n\n"
                            f"Pytanie: {tekst_pytania}\n\n"
                            f"Odpowiedź: {tekst_odpowiedzi}\n\n"
                            f"---\n" 
                        )
                        f_out_qa.write(sformatowany_tekst)
                f_out_qa.flush()
            
            # Opóźnienie, aby uniknąć przekroczenia limitów zapytań API
            time.sleep(1.5)

    print(f"\nGotowe! Dane zapisano do pliku: {PLIK_WYNIKOWY_QA}")

if __name__ == "__main__":
    main()
