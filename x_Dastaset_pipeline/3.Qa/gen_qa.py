import json
import os
import re
import sys
import time
import logging
import argparse
from tqdm import tqdm  # type: ignore
from openai import OpenAI, APIConnectionError, RateLimitError, APIStatusError, AuthenticationError  # type: ignore
from dotenv import load_dotenv  # type: ignore

# run: python D:\MGR_2026\xxxxxxxxxxxDastaset_pipeline\3.Qa\gen_qa.py uokik

# --- Konfiguracja ---
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '..', '.env'))

API_KEY = os.getenv("OPENAI_API_KEY", "")
NAZWA_MODELU = os.getenv("OPENAI_MODEL_NAME", "")
# Model do generacji QA — domyślnie gpt-4o-mini (lepsze przestrzeganie złożonych instrukcji niż gpt-3.5)
NAZWA_MODELU_GENERACJI = os.getenv("OPENAI_MODEL_NAME_GENERATION", "gpt-4o-mini")

KATALOG_BAZOWY = os.path.dirname(__file__)
KATALOG_WEJSCIOWY = os.path.join(KATALOG_BAZOWY, '..', '2.requirements', 'output')
KATALOG_WYNIKOWY = os.path.join(KATALOG_BAZOWY, 'output')

DOMENY = {
    "opieka": {"input": "req_opieka.json", "output": "dataset_opieka.txt"},
    "rynek":  {"input": "req_rynek.json",  "output": "dataset_rynek.txt"},
    "uokik": {"input": "req_uokik.json",  "output": "dataset_uokik.txt"},
}

# Błędy API, przy których warto ponowić próbę
BLEDY_DO_PONOWIENIA = (APIConnectionError, RateLimitError, APIStatusError)

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(KATALOG_BAZOWY, "gen_qa.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# --- Prompt systemowy ---
PROMPT_SYSTEMOWY = (
    "Jesteś czołowym ekspertem od inżynierii wymagań oraz tworzenia wysokiej jakości "
    "danych treningowych (Instruction Tuning) dla modeli językowych 7-11B w architekturze RAG. "
    "Odpowiadasz WYŁĄCZNIE w języku polskim. "
    "Dbasz o to, aby pytania precyzyjnie dotykały reguł biznesowych, walidacji danych, "
    "uprawnień ról i wyjątków (zgodnie z konwencją inżynierii oprogramowania), "
    "a odpowiedzi były zwięzłe, bez zapychaczy stylistycznych i ściśle oparte na dostarczonym kontekście. "
    "Generujesz tyle par QA, ile jest wartościowych pytań do zadania na podstawie danego fragmentu — "
    "nie ograniczasz się sztucznie, ale też nie generujesz pytań niskiej jakości tylko dla ilości."
)


# === PARSOWANIE ARGUMENTÓW ===

def parsuj_argumenty():
    """Parsowanie argumentow wiersza polecen - wybor domeny."""
    parser = argparse.ArgumentParser(
        description="Generator par Pytanie-Odpowiedz z wymagan funkcjonalnych"
    )
    parser.add_argument(
        "domena",
        choices=DOMENY.keys(),
        help="Domena do przetworzenia (opieka / rynek / uokik)"
    )
    parser.add_argument(
        "--temperatura",
        type=float,
        default=1.0,
        help="Temperatura generacji (domyslnie: 1.0, modele o1 nie obsluguja innej)"
    )
    parser.add_argument(
        "--max-prob",
        type=int,
        default=3,
        help="Maksymalna liczba ponownych prob przy bledzie API (domyslnie: 3)"
    )
    return parser.parse_args()


# === EKSTRAKCJA FRAGMENTÓW ===

def pobierz_fragmenty_z_json(sciezka_pliku):
    """
    Wczytuje i przetwarza plik JSON zawierający historyjki użytkownika i kryteria akceptacji.
    Każde kryterium akceptacji jest łączone z historyjką użytkownika w osobny fragment,
    co pozwala na bardziej precyzyjne generowanie par QA.

    Jeśli dostępny jest kontekst źródłowy (z nowego pipeline), dołącza go do fragmentu.

    Args:
        sciezka_pliku (str): Ścieżka do pliku JSON.

    Returns:
        list: Lista fragmentów tekstowych, gdzie każdy fragment to połączona
              historyjka użytkownika z jednym kryterium akceptacji.
    """
    if not os.path.exists(sciezka_pliku):
        logger.error(f"Plik '{sciezka_pliku}' nie został znaleziony.")
        return []

    logger.info(f"Przetwarzam plik JSON: {sciezka_pliku}")

    try:
        with open(sciezka_pliku, 'r', encoding='utf-8') as f:
            dane = json.load(f)
    except json.JSONDecodeError:
        logger.error(f"Plik '{sciezka_pliku}' nie jest poprawnym plikiem JSON.")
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


# === PROMPT GENERUJĄCY ===

def stworz_prompt_generujacy(fragment_tekstu: str) -> str:
    """
    Tworzy prompt instruujący LLM do generowania par QA przeznaczonych
    do fine-tuningu QLoRA modeli 7-11B z wsparciem RAG.
    Odpowiedzi oparte na kontekście, z logicznym wnioskowaniem domenowym.
    """
    return f"""\
Jesteś wybitnym ekspertem od inżynierii wymagań oraz analizy systemowej. 
Twoim zadaniem jest stworzenie zestawu wartościowych par Pytanie-Odpowiedź (QA) na podstawie dostarczonego fragmentu wymagań funkcjonalnych (historyjka użytkownika i kryterium akceptacji). 

### CEL DANYCH:
Pary te posłużą do fine-tuningu modelu 7-11B. Chcemy nauczyć model precyzyjnego wnioskowania i udzielania zwięzłych, rzeczowych odpowiedzi na pytania inżynieryjne 
w oparciu o dostarczone wymagania funkcjonalne (które w systemie produkcyjnym będą wstrzykiwane jako kontekst RAG).

### KLUCZOWE ZASADY GENEROWANIA QA:

1. **Język:** Cała odpowiedź musi być wyłącznie w języku polskim.

2. **KONWENCJA INŻYNIERII OPROGRAMOWANIA (Precyzja merytoryczna):**
   - Pytania nie mogą być powierzchowne ani banalne (np. "O czym jest to wymaganie?"). 
   - Muszą wnikać w esencję specyfikacji techniczno-funkcjonalnej oprogramowania i badać:
     * **Reguły biznesowe:** Warunki konieczne do wykonania akcji, stany logiczne obiektów i spójność danych.
     * **Autoryzację i role (RBAC):** Kto i z jakimi uprawnieniami może wywołać daną akcję.
     * **Obsługę wyjątków i błędów:** Reakcję systemu na niepoprawne dane lub naruszenie warunków początkowych.
     * **Warunki brzegowe:** Alternatywne przepływy, limity liczbowe lub czasowe.
   - **OBOWIĄZKOWE SZABLONY PYTAŃ:** Każde pytanie merytoryczne MUSI pasować do jednego z poniższych szablonów:
     * „Jak system reaguje, gdy [akcja z kryterium]?”
     * „Co jest warunkiem koniecznym do [rezultat z kryterium]?”
     * „W jaki sposób system weryfikuje [walidacja z kryterium]?”
     * „Kto jest uprawniony do [akcja z kryterium]?”
     * „Jaki jest oczekiwany rezultat, gdy [warunek z kryterium]?”
     * „Co się stanie, jeśli [warunek brzegowy / błąd z kryterium]?”
   - **ZAKAZANE SZABLONY PYTAŃ (nigdy ich nie używaj):**
     * ❌ „Jakie są cele / główne cele...”
     * ❌ „Jakie działania może wykonywać...”
     * ❌ „O czym jest to wymaganie / historyjka...”
     * ❌ „Jakie elementy powinny zapewnić wysoką jakość...”
     * ❌ „Jakie są główne założenia / zasady...”
     Pytania z tych szablonów prowadzą do odpowiedzi-sloganów (ogólników), a nie do twardej wiedzy technicznej.

3. **SPÓJNOŚĆ I GROUNDING (Absolutny zakaz halucynacji w odpowiedziach merytorycznych):**
   - Z wyjątkiem celowych pytań o rejekcję (punkt 4), każda odpowiedź MUSI wynikać bezpośrednio z dostarczonego fragmentu wymagań (historyjka użytkownika i kryterium akceptacji w sekcji 'Fragment do analizy').
   - Kategorycznie zabrania się wymyślania/halucynowania reguł, zachowań systemu, ograniczeń lub przepływów, które nie są bezpośrednio opisane lub logicznie i bezsprzecznie implikowane przez dostarczony tekst! Jeśli dany aspekt (np. zachowanie systemu przy błędzie) nie jest opisany w kontekście, to pytanie o ten aspekt jest pytaniem o brak danych i musi otrzymać standardową odpowiedź rejekcyjną (zgodnie z punktem 4).
   - Pojęcia w parach QA muszą być **w 100% spójne z terminologią zastosowaną w pliku wymagań**. Jeśli wymaganie mapuje pojęcie techniczne na biznesowe (np. *WYSIWYG* $\rightarrow$ *wizualny edytor treści*), 
   musisz bezwzględnie używać tego czystego, biznesowego pojęcia.
   - Dla pytań merytorycznych kategorycznie zabrania się wymyślania nazw technologii, bibliotek czy baz danych niewymienionych w dostarczonym fragmencie wymagań.

4. **TRENING REJEKCJI / NEGATYWNY (Obsługa pytań o nieobecne dane):**
   - Aby model nauczył się poprawnie odpowiadać "brak danych", zbiór musi zawierać celowe pytania o nieobecne w kontekście szczegóły techniczne (np. konkretny system bazodanowy, framework programistyczny czy protokół) LUB brakujące reguły funkcjonalne/biznesowe, które nie zostały opisane w podanym fragmencie.
   - Przykładowe pytanie: *„Jaki system bazodanowy przechowuje te dane?”* lub *„W jakim języku programowania napisać ten moduł?”* lub *„Jak system reaguje na próbę dodania użytkownika bez uprawnień?”* (jeśli nie ma tego w kryteriach).
   - Na to pytanie odpowiedź MUSI brzmieć dokładnie: *"Dostarczone wymagania funkcjonalne nie precyzują tych informacji."* lub *"Dostarczony dokument nie zawiera szczegółów technicznych ani implementacyjnych na ten temat."*.

   ⚠️ **KRYTYCZNA REGUŁA WALIDACJI PYTAŃ REJEKCYJNYCH:**
   PRZED wygenerowaniem pytania rejekcyjnego, MUSISZ wykonać następującą weryfikację:
   - Przeczytaj cały podany fragment (historyjkę + kryterium akceptacji).
   - Sprawdź, czy odpowiedź na planowane pytanie rejekcyjne NIE znajduje się w żadnym fragmencie tekstu.
   - Jeśli JAKIKOLWIEK element kontekstu odpowiada na to pytanie (nawet pośrednio lub synonimicznie) — to pytanie NIE MOŻE być pytaniem rejekcyjnym. Musisz wymyślić inne pytanie o informację naprawdę nieobecną.
   - Przykład błędu: Jeśli fragment mówi o stronie "w języku polskim i angielskim", pytanie "Jakie języki mają być obsługiwane?" z odpowiedzią rejekcyjną jest FAŁSZYWYM NEGATYWEM i jest ZAKAZANE.
   - Bezpieczne pytania rejekcyjne dotyczą ZAWSZE: konkretnej technologii/bazy danych/frameworka, protokołu komunikacji, wydajności (ile requestów/s), infrastruktury serwerowej — czyli aspektów implementacyjnych, których wymagania funkcjonalne z natury nie opisują.

5. **ZWIĘZŁOŚĆ I ABSOLUTNY ZAKAZ SLOPU (Anti-Slop):**
   - Odpowiedź musi być krótka i treściwa: **1-3 zdania, maksymalnie 50 słów**.
   - Odpowiedź musi zaczynać się **BEZPOŚREDNIO od merytorycznego faktu** (nie dotyczy formułek rejekcyjnych z punktu 4). 
   - Kategorycznie zakazuje się zwrotów grzecznościowych i wstępów typu: *„Na podstawie dostarczonego fragmentu...”*, *„Zgodnie z wymaganiem...”*, *„Jak wskazuje kontekst...”*.

6. **ILOŚĆ I FORMAT:**
   - Wygeneruj od **3 do 6 par merytorycznych** (punkt 2-3) — tyle, ile wartościowych, UNIKALNYCH pytań da się zadać na podstawie fragmentu. Jeśli fragment jest bogaty — generuj więcej. Jeśli fragment jest prosty — wystarczy 3. NIE generuj pytań niskiej jakości tylko dla ilości.
   - Dodaj dokładnie **1 pytanie rejekcyjne** (punkt 4) — zawsze na końcu, po wszystkich pytaniach merytorycznych.
   - Format każdej pary:
Pytanie: [treść pytania]
Odpowiedź: [zwięzła odpowiedź]
---
   - Odpowiedzi merytoryczne muszą być bezpośrednie i treściwe. Kategorycznie zabrania się formułowania odpowiedzi w formie pytań (np. "Tak, a co z...?").

### PRZYKŁADY ZAKAZANYCH PAR QA (anty-wzorce — NIGDY nie generuj takich par):

❌ ZAKAZANE — pytanie o ogólne cele zamiast o zachowanie systemu:
Pytanie: Jakie są główne cele funkcjonalne dwujęzycznej strony?
Odpowiedź: Głównym celem jest udostępnienie treści w dwóch językach.
POWÓD: To ogólnik — powtarza slogan z user story. Nie pyta o konkretne zachowanie systemu (co się dzieje po kliknięciu, jak system waliduje, jaki błąd wyświetla).

❌ ZAKAZANE — fałszywy negatyw (informacja JEST w kontekście):
Pytanie: Jakie języki mają być obsługiwane przez portal?
Odpowiedź: Dostarczone wymagania funkcjonalne nie precyzują tych informacji.
POWÓD: Fragment WPROST mówi o języku polskim i angielskim. To fałszywy negatyw — uczy model odmawiać odpowiedzi na pytania, na które powinien odpowiedzieć.

❌ ZAKAZANE — odpowiedź-slogan bez treści technicznej:
Pytanie: Jakie elementy dokumentacji muszą zapewnić wysoką jakość?
Odpowiedź: Dokumentacja musi być klarowna, zgodna ze standardami oraz kompletna.
POWÓD: "Klarowna", "kompletna" to hasła marketingowe. Nie opisują mierzalnego zachowania systemu.

### PRZYKŁAD POPRAWNEJ ODPOWIEDZI

**Wejście:**
Historyjka użytkownika: Jako redaktor portalu, chcę mieć możliwość publikowania artykułów w dwóch wersjach językowych, aby udostępnić treści użytkownikom krajowym i zagranicznym.
Kryterium akceptacji: Mając przygotowany artykuł w panelu redakcyjnym, Gdy wybiorę opcję publikacji w wersji polskiej i angielskiej, Wtedy artykuł będzie widoczny na odpowiednich wersjach językowych portalu.

**Odpowiedź:**
Pytanie: Jakie wersje językowe artykułu może wybrać redaktor podczas publikacji w panelu redakcyjnym?
Odpowiedź: Redaktor ma możliwość wyboru wersji polskiej i angielskiej.
---
Pytanie: Jak system reaguje, gdy redaktor wybierze publikację w wersji polskiej i angielskiej?
Odpowiedź: Artykuł staje się widoczny na odpowiednich wersjach językowych portalu — polskiej i angielskiej.
---
Pytanie: Co jest warunkiem koniecznym do opublikowania artykułu w wybranej wersji językowej?
Odpowiedź: Artykuł musi być przygotowany w panelu redakcyjnym, a redaktor musi wybrać opcję publikacji z określeniem wersji językowej.
---
Pytanie: Jaka baza danych jest wykorzystywana do przechowywania wielojęzycznych artykułów w systemie?
Odpowiedź: Dostarczone wymagania funkcjonalne nie precyzują tych informacji. Dokumentacja nie zawiera szczegółów technicznych ani implementacyjnych na temat wybranej bazy danych.
---

### ZADANIE DO WYKONANIA
**Fragment do analizy:**
{fragment_tekstu}

**Twoja odpowiedź (od 3 do 6 par merytorycznych + 1 rejekcyjna, w języku polskim, bez komentarzy i markdown):**
"""


# === WYWOŁANIE API ===

def generuj_qa_z_fragmentu(klient, fragment_tekstu, temperatura=1.0, max_prob=3):
    """
    Wysyła zapytanie do API OpenAI i zwraca wygenerowane pary Pytanie-Odpowiedź.
    Implementuje eksponencjalny backoff i rozróżnia typy błędów.
    """
    for proba in range(max_prob):
        try:
            kwargs = {
                "model": NAZWA_MODELU_GENERACJI,
                "messages": [
                    {"role": "system", "content": PROMPT_SYSTEMOWY},
                    {"role": "user", "content": stworz_prompt_generujacy(fragment_tekstu)}
                ]
            }

            # Modele o1-preview i o1-mini nie obsługują parametru temperature.
            # Przekazujemy go tylko dla innych modeli, gdy temperatura jest różna od 1.0.
            if "o1" not in NAZWA_MODELU.lower() and temperatura != 1.0:
                kwargs["temperature"] = temperatura

            odpowiedz = klient.chat.completions.create(**kwargs)

            if not odpowiedz.choices:
                logger.warning("API zwróciło pustą listę 'choices'.")
                return None

            tresc = odpowiedz.choices[0].message.content

            if odpowiedz.choices[0].finish_reason == "length":
                logger.warning("Odpowiedź została obcięta (limit tokenów).")

            return tresc

        except AuthenticationError as e:
            logger.error(f"Błąd uwierzytelniania (nie ponawiam): {e}")
            return None

        except BLEDY_DO_PONOWIENIA as e:
            czas_oczekiwania = 20 * (2 ** proba)  # 20s, 40s, 80s
            logger.warning(f"Błąd API: {e}")
            if proba < max_prob - 1:
                logger.info(f"Ponawiam próbę {proba + 2}/{max_prob} za {czas_oczekiwania}s...")
                time.sleep(czas_oczekiwania)
            else:
                logger.error(f"Wyczerpano {max_prob} prób dla fragmentu.")

        except Exception as e:
            logger.error(f"Nieoczekiwany błąd ({type(e).__name__}): {e}")
            return None

    return None


def oczysc_i_waliduj_odpowiedz(pytanie: str, odpowiedz: str) -> str:
    """
    Oczyszcza odpowiedź z fraz-zapychaczy (anti-slop) 
    oraz weryfikuje czy nie przedostały się zakazane terminy techniczne,
    wycieki parsera, lub odpowiedzi będące pytaniami.
    Zwraca oczyszczoną odpowiedź lub pusty string, jeśli odpowiedź kwalifikuje się do odrzucenia.
    """
    odpowiedz_clean = odpowiedz.strip()
    
    # Wyczyszczenie podwójnego separatora / myślników z odpowiedzi
    odpowiedz_clean = re.sub(r'\n?\s*-+\s*$', '', odpowiedz_clean).strip()
    
    # 1. Sprawdzenie, czy odpowiedź nie jest pusta lub za krótka
    if not odpowiedz_clean or len(odpowiedz_clean.split()) < 2:
        logger.warning(f"[FILTR QA] Odrzucono zbyt krótką odpowiedź: '{odpowiedz_clean}'")
        return ""

    # 2. Sprawdzenie, czy w odpowiedzi nie przedostało się słowo kluczowe "Pytanie:"
    # co świadczy o błędzie parsera (połknięciu kolejnego bloku)
    caly_tekst_odp_l = odpowiedz_clean.lower()
    if "pytanie:" in caly_tekst_odp_l or "pytanie " in caly_tekst_odp_l or "pytania" in caly_tekst_odp_l:
        logger.warning(f"[FILTR QA] Odrzucono odpowiedź zawierającą słowo 'pytanie' (prawdopodobny wyciek parsera): '{odpowiedz_clean}'")
        return ""

    # 3. Sprawdzenie, czy odpowiedź sama w sobie nie jest pytaniem (brak pytań w odpowiedziach!)
    jest_odmowa = any(ref_pat in caly_tekst_odp_l for ref_pat in ["nie precyzują", "nie precyzuje", "nie zawiera", "brak informacji", "nie zostało opisane"])
    
    if not jest_odmowa:
        # Jeśli odpowiedź nie jest odmową, a zawiera znak zapytania, odrzucamy ją
        if "?" in odpowiedz_clean:
            logger.warning(f"[FILTR QA] Odrzucono odpowiedź merytoryczną zawierającą znak zapytania: '{odpowiedz_clean}'")
            return ""
        
        # Jeśli odpowiedź merytoryczna zaczyna się od typowych zaimków pytających i kończy na strukturę pytajną
        zaimki_pytajne = ["czy ", "jak ", "dlaczego ", "kiedy ", "kto ", "co ", "który ", "które ", "jaki ", "jakie "]
        if any(caly_tekst_odp_l.startswith(zaimek) for zaimek in zaimki_pytajne):
            logger.warning(f"[FILTR QA] Odrzucono odpowiedź merytoryczną sformułowaną jako pytanie: '{odpowiedz_clean}'")
            return ""

    # Wyrażenie regularne usuwające najczęstsze zwroty wprowadzające LLM (anti-slop)
    wzorce_slopu = [
        # na podstawie...
        r"^(?:tak,\s*|nie,\s*)?(?:na\s+podstawie\s+(?:dostarczone[goj]|dostarczonych)\s+(?:fragmentu|dokumentacji|kontekstu|wymagań|wymagań\s+funkcjonalnych|wymogu|kryteriów)(?:,\s*|\s+))",
        r"^(?:tak,\s*|nie,\s*)?(?:na\s+podstawie\s+(?:fragmentu|dokumentacji|kontekstu|wymagań|wymagań\s+funkcjonalnych|wymogu|kryteriów)(?:,\s*|\s+))",
        
        # zgodnie z...
        r"^(?:tak,\s*|nie,\s*)?(?:zgodnie\s+z\s+(?:dostarczonymi|dostarczonym|dostarczoną)\s+(?:kryteriami|kryterium|wymaganiem|wymaganiami|wymogami|wymogiem|kontekstem|specyfikacją)(?:,\s*|\s+))",
        r"^(?:tak,\s*|nie,\s*)?(?:zgodnie\s+z\s+(?:kryteriami|kryterium|wymaganiem|wymaganiami|wymogami|wymogiem|kontekstem|specyfikacją)(?:,\s*|\s+))",
        
        # w oparciu o...
        r"^(?:tak,\s*|nie,\s*)?(?:w\s+oparciu\s+o\s+(?:dostarczone\s+)?(?:kontekst|kryteria|wymagania|specyfikację)(?:,\s*|\s+))",
        
        # jak wynika z...
        r"^(?:tak,\s*|nie,\s*)?(?:jak\s+wynika\s+z\s+(?:dostarczone[goj]|dostarczonych\s+)?(?:kontekstu|fragmentu|dokumentacji|wymagań|wymogów)(?:,\s*|\s+))",
        
        # kontekst/dokumentacja/wymaganie wskazuje/określa, że...
        r"^(?:dostarczony\s+)?(?:kontekst|dokumentacja|wymaganie|kryterium|wymóg)\s+(?:wskazuje|określa|mówi|zakłada|informuje|precyzuje),\s+że\s+",
    ]
    
    for wzorzec in wzorce_slopu:
        match = re.match(wzorzec, odpowiedz_clean, re.IGNORECASE)
        if match:
            # Usuwamy slop
            odpowiedz_clean = odpowiedz_clean[match.end():].strip()
            # Upewniamy się, że pierwsza litera jest wielka
            if odpowiedz_clean:
                odpowiedz_clean = odpowiedz_clean[0].upper() + odpowiedz_clean[1:]
            break
            
    # Lista zakazanych słów technicznych (analogicznie do generate_req.py)
    ZAKAZANE = {
        "react", "angular", "vue", "html", "css", "postgres", "mysql", "redis",
        "mongodb", "jwt", "ldap", "rest api", "webhook", "active directory"
    }
    
    caly_tekst = (pytanie + " " + odpowiedz_clean).lower()
    for termin in ZAKAZANE:
        if termin in caly_tekst:
            # Ignorujemy, jeśli to jest nasza negatywna odpowiedź treningowa o braku technologii
            if "nie precyzują" in odpowiedz_clean or "nie zawiera" in odpowiedz_clean:
                continue
            logger.warning(f"[FILTR QA] Odrzucono parę QA z powodu słowa technicznego: '{termin}'")
            return ""
            
    return odpowiedz_clean


# === GŁÓWNY SKRYPT ===

def main():
    """Główna funkcja pipeline — generowanie par QA z wymagań funkcjonalnych."""
    args = parsuj_argumenty()

    if not API_KEY:
        logger.error("Brak klucza API - ustaw OPENAI_API_KEY w pliku .env")
        sys.exit(1)

    if not NAZWA_MODELU:
        logger.error("Brak nazwy modelu - ustaw OPENAI_MODEL_NAME w pliku .env")
        sys.exit(1)

    # Ścieżki na podstawie wybranej domeny
    konfiguracja = DOMENY[args.domena]
    plik_wejsciowy = os.path.join(KATALOG_WEJSCIOWY, konfiguracja["input"])
    plik_wynikowy = os.path.join(KATALOG_WYNIKOWY, konfiguracja["output"])

    logger.info(f"=== Pipeline QA: domena '{args.domena}' ===")
    logger.info(f"Model generacji: {NAZWA_MODELU_GENERACJI} | Temperatura: {args.temperatura}")
    logger.info(f"Wejście:  {plik_wejsciowy}")
    logger.info(f"Wyjście:  {plik_wynikowy}")

    klient = OpenAI(api_key=API_KEY)
    fragmenty = pobierz_fragmenty_z_json(plik_wejsciowy)
    
    # Usunięto tymczasowe ograniczenie próbki testowej, aby generować pełny zbiór danych
    # fragmenty = fragmenty[:5]

    if not fragmenty:
        logger.error("Nie znaleziono żadnych fragmentów do przetworzenia.")
        sys.exit(1)

    logger.info(f"\nZnaleziono {len(fragmenty)} fragmentów do przetworzenia.\n")

    # Upewnij się, że katalog wynikowy istnieje
    os.makedirs(KATALOG_WYNIKOWY, exist_ok=True)

    # --- Statystyki ---
    stat_par_qa = 0
    stat_fragmentow = 0
    stat_bledy_api = 0
    stat_bledy_parsowania = 0

    for i, fragment in enumerate(tqdm(fragmenty, desc="Generowanie par Pytanie-Odpowiedź")):
        wynik_generacji = generuj_qa_z_fragmentu(
            klient, fragment,
            temperatura=args.temperatura,
            max_prob=args.max_prob
        )

        if not wynik_generacji:
            stat_bledy_api += 1
            time.sleep(2)
            continue

        oczyszczony_wynik = wynik_generacji.strip()

        # Wyszukujemy wszystkie pary Pytanie/Odpowiedź w tekście za pomocą elastycznego wyrażenia regularnego,
        # które uwzględnia potencjalne pogrubienia markdown (**Pytanie:**, *Pytanie*:, itp.)
        wzorzec_qa = re.compile(
            r"\*?\*?\s*pytanie\s*\*?\*?\s*:\s*(.*?)\s*\n\s*\*?\*?\s*odpowied[zź]\s*\*?\*?\s*:\s*(.*?)(?=\n\s*\*?\*?\s*pytanie\s*:|\n\s*-+|$)", 
            re.IGNORECASE | re.DOTALL
        )
        
        dopasowania = wzorzec_qa.findall(oczyszczony_wynik)
        pary_do_zapisu = []
        
        for tekst_pytania, tekst_odpowiedzi in dopasowania:
            tekst_pytania = tekst_pytania.strip()
            tekst_odpowiedzi = tekst_odpowiedzi.strip()

            # Oczyszczanie z lania wody (anti-slop) i filtracja technologii
            oczyszczona_odp = oczysc_i_waliduj_odpowiedz(tekst_pytania, tekst_odpowiedzi)
            if not oczyszczona_odp:
                continue  # Pomijamy tę parę (odrzucona przez filtr)

            sformatowany_tekst = (
                f"Na podstawie poniższego kontekstu, odpowiedz na pytanie.\n\n"
                f"Kontekst:\n{fragment}\n\n"
                f"Pytanie: {tekst_pytania}\n\n"
                f"Odpowiedź: {oczyszczona_odp}\n\n"
                f"---\n"
            )
            pary_do_zapisu.append(sformatowany_tekst)
            stat_par_qa += 1
            
        if not dopasowania:
            stat_bledy_parsowania += 1

        # Progresywny zapis — dopisujemy do pliku po każdym fragmencie
        if pary_do_zapisu:
            # Użyj trybu 'w' przy pierwszym zapisie, 'a' przy kolejnych
            tryb = 'w' if i == 0 and stat_fragmentow == 0 else 'a'
            with open(plik_wynikowy, tryb, encoding='utf-8') as f_out:
                for tekst in pary_do_zapisu:
                    f_out.write(tekst)
            stat_fragmentow += 1

        if (i + 1) % 10 == 0:
            logger.info(f"  Zapisano progres: {stat_par_qa} par QA ({i + 1}/{len(fragmenty)} fragmentów)")

        # Opóźnienie między zapytaniami (rate limit)
        time.sleep(2)

    # --- Raport końcowy ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("RAPORT KOŃCOWY")
    logger.info("=" * 60)
    logger.info(f"  Fragmentów przetworzonych:     {len(fragmenty)}")
    logger.info(f"  Fragmentów z wynikami:          {stat_fragmentow}")
    logger.info(f"  Par QA wygenerowanych:          {stat_par_qa}")
    logger.info(f"  Błędów parsowania par:          {stat_bledy_parsowania}")
    logger.info(f"  Błędów API:                     {stat_bledy_api}")
    logger.info(f"  Dane zapisano do: {plik_wynikowy}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
