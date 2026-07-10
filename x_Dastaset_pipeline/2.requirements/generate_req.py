import os
import re
import sys
import time
import json
import logging
import argparse
from tqdm import tqdm  # type: ignore
from openai import OpenAI, APIConnectionError, RateLimitError, APIStatusError, AuthenticationError  # type: ignore
from dotenv import load_dotenv  # type: ignore

# run: python D:\MGR_2026\x_Dastaset_pipeline\2.requirements\generate_req.py uokik

# --- Konfiguracja ---
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '..', '.env'))

API_KEY = os.getenv("OPENAI_API_KEY", "")
NAZWA_MODELU = os.getenv("OPENAI_MODEL_NAME", "")
# Model do generacji wymagań/QA — domyślnie gpt-4o-mini (lepsze przestrzeganie instrukcji niż gpt-3.5)
NAZWA_MODELU_GENERACJI = os.getenv("OPENAI_MODEL_NAME_GENERATION", "gpt-4o-mini")

KATALOG_BAZOWY = os.path.dirname(__file__)
KATALOG_WEJSCIOWY = os.path.join(KATALOG_BAZOWY, '..', '1.pdf', 'output')
KATALOG_WYNIKOWY = os.path.join(KATALOG_BAZOWY, 'output')

DOMENY = {
    "opieka": {"input": "opieka.txt", "output": "req_opieka.json"},
    "opieka_v2": {"input": "opieka_v2.txt", "output": "req_opieka_v2.json"},
    "rynek":  {"input": "rynek.txt",  "output": "req_rynek.json"},
    "uokik": {"input": "uokik.txt",  "output": "req_uokik.json"},
}

# Błędy API, przy których warto ponowić próbę
BLEDY_DO_PONOWIENIA = (APIConnectionError, RateLimitError, APIStatusError)

# --- Filtr anty-halucynacyjny ---
ZAKAZANE_TERMINY = {
    # Frameworki / biblioteki
    "react", "angular", "vue", "svelte", "next.js", "nuxt",
    "spring", "spring boot", "django", "flask", "fastapi", "express",
    "laravel", "rails", "ruby on rails", ".net", "asp.net", "blazor",
    "hibernate", "sequelize", "prisma", "typeorm",
    # Bazy danych
    "sql", "mysql", "postgresql", "postgres", "mongodb", "redis",
    "elasticsearch", "cassandra", "oracle", "sqlite", "nosql",
    # Języki programowania
    "javascript", "typescript", "python", "java", "c#", "c++",
    "golang", "rust", "kotlin", "swift", "php", "ruby",
    # Architektura / infrastruktura / integracje
    "microservice", "docker", "kubernetes", "k8s",
    "aws", "azure", "gcp", "lambda",
    "rest api", "graphql", "grpc", "websocket", "rabbitmq", "kafka",
    "ci/cd", "jenkins", "github actions", "terraform",
    # Ogólne terminy techniczne i standardy implementacyjne
    "backend", "frontend", "full-stack", "fullstack",
    "framework", "library", "sdk",
    "endpoint", "middleware", "load balancer",
    # Protokoły i technologie zidentyfikowane w testach jako szkodliwe
    "html", "html5", "css", "css3", "google analytics", "analytics", 
    "search console", "opengraph", "open graph", "snippets", "google snippets",
    "ldap", "active directory", "jwt", "token jwt",
    # Wymagania niefunkcjonalne i standardy techniczne (nowe filtry)
    "utf-8", "utf8", "unicode", "markup validation", "validation service",
    "kodowanie znaków", "wysiwyg"
}

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(KATALOG_BAZOWY, "generate_req.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# --- Prompt systemowy ---
PROMPT_SYSTEMOWY = (
    "Jesteś ekspertem od inżynierii wymagań funkcjonalnych. "
    "Odpowiadasz WYŁĄCZNIE w języku polskim — nie używasz żadnych angielskich słów ani zwrotów. "
    "ABSOLUTNIE ZABRONIONE jest wspominanie jakichkolwiek technologii, frameworków, "
    "bibliotek, baz danych, języków programowania, architektur systemowych "
    "czy szczegółów implementacyjnych. "
    "Opisujesz wyłącznie konkretną, funkcjonalną logikę biznesową. KATEGORYCZNIE ZABRANIA SIĘ opisywania "
    "wymagań o charakterze deklaratywnym, ogólnym lub czysto biznesowym (np. o jakości dokumentacji, "
    "zadowoleniu klienta, estetyce portalu). Każde wymaganie musi opisywać konkretny przepływ funkcjonalny: "
    "wejście użytkownika, walidację danych, zmianę stanu systemu lub obsługę błędów. "
    "Zawsze zwracasz wyłącznie poprawny JSON — bez komentarzy, bez znaczników Markdown."
)


# === PARSOWANIE ARGUMENTÓW ===

def parsuj_argumenty():
    """Parsowanie argumentów wiersza poleceń — wybór domeny."""
    parser = argparse.ArgumentParser(
        description="Generator wymagań funkcjonalnych z dokumentacji PDF→TXT"
    )
    parser.add_argument(
        "domena",
        choices=DOMENY.keys(),
        help="Domena dokumentacji do przetworzenia (opieka / rynek / uokik)"
    )
    parser.add_argument(
        "--temperatura",
        type=float,
        default=1.0,
        help="Temperatura generacji (domyslnie: 1.0, modele typu o1 nie obsluguja innej)"
    )
    parser.add_argument(
        "--max-prob",
        type=int,
        default=3,
        help="Maksymalna liczba ponownych prob przy bledzie API (domyslnie: 3)"
    )
    return parser.parse_args()


# === EKSTRAKCJA FRAGMENTÓW ===

def pobierz_fragmenty_z_txt(sciezka_pliku):
    """Wczytuje plik TXT i dzieli na oczyszczone fragmenty (chunki)."""
    if not os.path.exists(sciezka_pliku):
        logger.error(f"Plik '{sciezka_pliku}' nie został znaleziony.")
        return []

    logger.info(f"Przetwarzam plik tekstowy: {sciezka_pliku}")
    with open(sciezka_pliku, 'r', encoding='utf-8') as f:
        tresc = f.read()

    czesci = tresc.split('=============== KONIEC CZĘŚCI ===============')

    wszystkie_oczyszczone_fragmenty = []
    wzorzec_zrodla = re.compile(r'<źródło>.*?</źródło>', re.DOTALL)

    for czesc in tqdm(czesci, desc="Czyszczenie fragmentów tekstu"):
        oczyszczona_czesc = re.sub(r'=============== STRONA.*===============', '', czesc)
        # Usunięcie nagłówków "CZĘŚĆ X/Y"
        oczyszczona_czesc = re.sub(r'=============== CZĘŚĆ \d+/\d+ ===============', '', oczyszczona_czesc)
        oczyszczona_czesc = wzorzec_zrodla.sub('', oczyszczona_czesc)

        oczyszczona_czesc = oczyszczona_czesc.replace('\n', ' ').strip()
        oczyszczona_czesc = re.sub(r'\s+', ' ', oczyszczona_czesc)

        if oczyszczona_czesc:
            wszystkie_oczyszczone_fragmenty.append(oczyszczona_czesc)

    return wszystkie_oczyszczone_fragmenty


# === PROMPT GENERUJĄCY ===

def stworz_prompt_generujacy(fragment_tekstu):
    """Buduje prompt generujący wymagania funkcjonalne z fragmentu tekstu."""
    return f"""
Twoje zadanie: Na podstawie poniższego fragmentu dokumentacji stwórz listę profesjonalnych wymagań funkcjonalnych.

### KLUCZOWE ZASADY:

1. Język i Bezwzględna Poprawność Gramatyczna:
   - Cała odpowiedź MUSI być wyłącznie w języku polskim.
   - NIE UŻYWAJ żadnych angielskich słów ani zwrotów (np. Given, When, Then, user story, acceptance criteria).
   - Zamiast Given/When/Then stosuj polskie odpowiedniki: Mając / Gdy / Wtedy.
   - Dbaj o bezbłędną gramatykę języka polskiego, poprawną odmianę czasowników i spójność stylistyczną.
   - KATEGORYCZNIE ZAKAZUJE SIĘ stosowania skrótów myślowych, uciętych sformułowań lub równoważników zdań w kryteriach akceptacji (np. zamiast złego sformułowania "Gdy przekazanie dokumentacji" użyj poprawnej formy osobowej: "Gdy nastąpi przekazanie dokumentacji" lub "Gdy Wykonawca przekaże dokumentację").

2. Format wyjściowy:
   - Zwróć WYŁĄCZNIE poprawną tablicę JSON `[...]`.
   - Nie dodawaj żadnego tekstu, komentarzy ani znaczników Markdown (```json, ``` itp.).
   - Każdy obiekt MUSI zawierać DOKŁADNIE dwa klucze:
     - "historia_uzytkownika" (typ: string)
     - "kryteria_akceptacji" (typ: tablica stringów)
   - NIE UŻYWAJ żadnych innych kluczy.

3. Historia użytkownika:
   - Format: "Jako [rola], chcę [funkcjonalność], aby [wartość biznesowa]."
   - Jedno wymaganie = jedna funkcjonalność.
   - Poziom: WYŁĄCZNIE funkcjonalny (biznesowy), skupiający się na poprawności z punktu widzenia inżynierii oprogramowania.

4. Kryteria akceptacji:
   - Minimum 3 rozbudowane kryteria na historię.
   - Każde kryterium w formacie BDD: "Mając [stan początkowy/kontekst], Gdy [akcja użytkownika lub zdarzenie - musi zawierać czasownik w formie osobowej], Wtedy [oczekiwany rezultat/zmiana stanu - musi zawierać czasownik w formie osobowej]."
   - Muszą być testowalne, jednoznaczne i precyzyjne.
   - Opisuj konkretne zachowania systemu, warunki brzegowe, walidację danych, logiczną obsługę błędów i oczekiwane rezultaty.
   - ZABRANIAJ ogólników typu „system działa poprawnie" — podawaj mierzalne efekty.

5. Zakres (Bezwzględny Zakaz Wymagań Niefunkcjonalnych):
   - Twórz WYŁĄCZNIE wymagania wynikające bezpośrednio z tekstu.
   - Możesz doprecyzować oczywiste kryteria i rozwinąć je o logiczne szczegóły spójne z kontekstem (walidacja, uprawnienia ról).
   - NIE wymyślaj nowych funkcji, których nie ma w tekście.
   - KATEGORYCZNIE IGNORUJ i POMIJAJ wymagania niefunkcjonalne oraz standardy czysto techniczne, takie jak: standardy kodowania znaków (np. UTF-8, Unicode), niskopoziomowe walidacje kodu i arkuszy stylów (np. testy Markup Validation Service, CSS Validation), protokoły sieciowe i szyfrowanie (np. TLS 1.3), a także wydajność, skalowalność i bezpieczeństwo infrastruktury. Skup się wyłącznie na konkretnej logice użytkowej. KATEGORYCZNIE ZABRANIA SIĘ generowania wymagań o charakterze deklaratywnym, ogólnym lub czysto biznesowym (np. o jakości dokumentacji, zadowoleniu klienta, estetyce portalu). Każde wymaganie musi opisywać konkretny, operacyjny przepływ funkcjonalny: wejście użytkownika, walidację danych, zmianę stanu systemu lub obsługę błędów.

6. BEZWZGLĘDNY ZAKAZ TECHNOLOGII (AGNOSTYCZNOŚĆ TECHNOLOGICZNA):
   - ZABRONIONE jest używanie nazw jakichkolwiek technologii, protokołów, standardów sieciowych, baz danych, języków programowania, bibliotek, frameworków czy komercyjnych usług.
   - Jeśli w tekście źródłowym występują pojęcia techniczne, MUSISZ przełożyć je na ich czyste opisy funkcjonalne i logiczne. Zastosuj następujący słownik mapowań:
     * HTML5 / CSS3 / JavaScript / frameworki JS / React / Single Page Application -> "responsywny i dynamiczny interfejs użytkownika"
     * Google Analytics / Search Console -> "zewnętrzne narzędzia do analizy ruchu i optymalizacji widoczności portalu"
     * Tagi OpenGraph / Google Snippets -> "metadane optymalizacyjne dla wyszukiwarek i platform społecznościowych"
     * JWT / tokeny sesyjne -> "bezpieczny token identyfikujący sesję użytkownika"
     * Active Directory / LDAP -> "centralny rejestr tożsamości i uprawnień"
     * Relacyjne bazy danych / PostgreSQL / MySQL -> "trwały, transakcyjny magazyn danych"
     * REST API / Webhooki -> "standardowy interfejs integracyjny / powiadomienia o zdarzeniach przesyłane do systemów zewnętrznych"
     * PDF / XLS / CSV -> "formaty dokumentów biurowych, arkuszy kalkulacyjnych i danych strukturyzowanych"
     * WYSIWYG -> "wizualny edytor treści"
     * Markup Validation Service / CSS Validation Service -> "narzędzia do automatycznej weryfikacji poprawności struktury interfejsu"

7. Maksymalizacja pokrycia:
   - Wyodrębnij KAŻDE wymaganie funkcjonalne zawarte w tekście — nawet jeśli jest wspomniane pośrednio.
   - Każde odrębne WF (wymaganie funkcjonalne) powinno stać się osobną historią użytkownika.
   - Im więcej trafnych, dobrze uzasadnionych wymagań, tym lepiej.

8. Jeśli brak danych – zwróć pustą tablicę `[]`.

### Przykład poprawnej odpowiedzi:
[
  {{
    "historia_uzytkownika": "Jako administrator portalu, chcę mieć możliwość zarządzania kontami użytkowników, aby kontrolować ich dostęp do modułów redakcyjnych.",
    "kryteria_akceptacji": [
      "Mając otwarty panel administracyjny, Gdy przejdę do listy kont, Wtedy system wyświetli pełną listę zarejestrowanych osób zawierającą nazwę użytkownika, przypisane role oraz status konta.",
      "Mając formularz tworzenia użytkownika, Gdy wprowadzę poprawne dane, przypiszę rolę redaktora i zatwierdzę formularz, Wtedy system utworzy nowe konto w stanie nieaktywnym i wyśle automatyczną wiadomość z odnośnikiem aktywacyjnym.",
      "Mając aktywne konto redaktora, Gdy zmienię jego status na zablokowany, Wtedy system natychmiast uniemożliwi temu użytkownikowi uwierzytelnienie i zakończy wszystkie jego aktywne sesje robocze."
    ]
  }}
]

### PRZYKŁADY ZAKAZANYCH WYMAGAŃ (anty-wzorce — NIGDY nie generuj takich wymagań):
❌ ZAKAZANE — zapis kontraktowy, nie wymaganie systemu:
  {{
    "historia_uzytkownika": "Jako Zamawiający, chcę określić czas realizacji etapu I i II umowy, aby zapewnić terminowość.",
    "kryteria_akceptacji": ["Mając podpisaną umowę, Gdy rozpocznie się etap I, Wtedy czas realizacji wynosi 90 dni."]
  }}
  POWÓD ODRZUCENIA: To jest warunek kontraktowy/harmonogramowy, nie przepływ funkcjonalny systemu. Nie opisuje żadnej akcji użytkownika w interfejsie.

❌ ZAKAZANE — subiektywna ocena estetyczna:
  {{
    "historia_uzytkownika": "Jako użytkownik portalu, chcę aby strona miała estetyczny układ elementów, aby korzystanie było przyjemne.",
    "kryteria_akceptacji": ["Mając stronę główną, Gdy ją otworze, Wtedy układ elementów jest estetyczny i przejrzysty."]
  }}
  POWÓD ODRZUCENIA: "Estetyczny" to ocena subiektywna. Kryterium nie opisuje żadnego mierzalnego zachowania systemu, walidacji ani zmiany stanu.

❌ ZAKAZANE — deklaratywny slogan o jakości:
  {{
    "historia_uzytkownika": "Jako kierownik projektu, chcę aby dokumentacja była klarowna i kompletna, aby zapewnić wysoką jakość.",
    "kryteria_akceptacji": ["Mając dokumentację, Gdy ją sprawdzę, Wtedy jest zgodna ze standardami i kompletna."]
  }}
  POWÓD ODRZUCENIA: "Klarowna", "kompletna", "zgodna ze standardami" to hasła marketingowe (wishful thinking). Brak konkretnego przepływu: co użytkownik klika, co system waliduje, jaki komunikat wyświetla.

### Fragment do analizy:
>>>
{fragment_tekstu}
>>>

Odpowiedź (wyłącznie poprawny JSON, tylko po polsku):
"""


# === PARSOWANIE I WALIDACJA JSON ===

def wyczysc_i_parsuj_json(surowy_tekst):
    """
    Czyści odpowiedź LLM ze znaczników Markdown i parsuje JSON.
    Zwraca sparsowany obiekt (list/dict) lub None w przypadku błędu.
    """
    if not surowy_tekst:
        return None

    tekst = surowy_tekst.strip()

    # Usunięcie znaczników Markdown (case-insensitive, z opcjonalnym językiem)
    tekst = re.sub(r'^```(?:json|JSON)?\s*\n?', '', tekst)
    tekst = re.sub(r'\n?```\s*$', '', tekst)
    tekst = tekst.strip()

    # Usunięcie BOM
    tekst = tekst.lstrip('\ufeff')

    # Próba znalezienia tablicy JSON, jeśli otoczona dodatkowym tekstem
    if not tekst.startswith('[') and not tekst.startswith('{'):
        match = re.search(r'(\[.*\])', tekst, re.DOTALL)
        if match:
            tekst = match.group(1)

    try:
        return json.loads(tekst)
    except json.JSONDecodeError:
        # Próba naprawy: trailing commas (częsty błąd LLM)
        tekst_naprawiony = re.sub(r',\s*([\]}])', r'\1', tekst)
        try:
            return json.loads(tekst_naprawiony)
        except json.JSONDecodeError as e:
            logger.warning(f"Nie udało się sparsować JSON: {e}")
            logger.warning(f"Otrzymano: {surowy_tekst[:200]}...")
            return None


def waliduj_wymaganie(wymaganie):
    """
    Sprawdza czy wymaganie ma prawidłową strukturę i nie zawiera
    zakazanych terminów technologicznych.
    Zwraca True jeśli wymaganie jest poprawne.
    """
    if not isinstance(wymaganie, dict):
        return False

    # Sprawdzenie wymaganych kluczy
    wymagane_klucze = {"historia_uzytkownika", "kryteria_akceptacji"}
    if not wymagane_klucze.issubset(wymaganie.keys()):
        # Próba naprawy: angielskie klucze → polskie
        if "user_story" in wymaganie and "historia_uzytkownika" not in wymaganie:
            wymaganie["historia_uzytkownika"] = wymaganie.pop("user_story")
        if "acceptance_criteria" in wymaganie and "kryteria_akceptacji" not in wymaganie:
            wymaganie["kryteria_akceptacji"] = wymaganie.pop("acceptance_criteria")

        if not wymagane_klucze.issubset(wymaganie.keys()):
            logger.warning(f"Odrzucono wymaganie — brak kluczy: {wymaganie.keys()}")
            return False

    if not isinstance(wymaganie["historia_uzytkownika"], str):
        return False
    if not isinstance(wymaganie["kryteria_akceptacji"], list):
        return False
    if len(wymaganie["kryteria_akceptacji"]) < 1:
        return False
    if not all(isinstance(k, str) for k in wymaganie["kryteria_akceptacji"]):
        return False

    # Filtr anty-halucynacyjny: sprawdzenie zakazanych terminów
    caly_tekst = (
        wymaganie["historia_uzytkownika"] + " " +
        " ".join(wymaganie["kryteria_akceptacji"])
    ).lower()

    for termin in ZAKAZANE_TERMINY:
        if termin in caly_tekst:
            logger.warning(
                f"[FILTR] Odrzucono wymaganie — wykryto termin techniczny: '{termin}' "
                f"w: \"{wymaganie['historia_uzytkownika'][:80]}...\""
            )
            return False

    return True


# === WYWOŁANIE API ===

def generuj_wymagania_z_fragmentu(klient, fragment_tekstu, temperatura=1.0, max_prob=3):
    """
    Wysyła zapytanie do API OpenAI i zwraca surową odpowiedź (string).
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
            # Zatem przekazujemy go tylko, gdy użytkownik ręcznie go zmieni z domyślnego 1.0.
            if temperatura != 1.0:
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


# === GŁÓWNY SKRYPT ===

def main():
    """Główna funkcja pipeline — generowanie wymagań funkcjonalnych."""
    args = parsuj_argumenty()

    if not API_KEY:
        logger.error("❌ Brak klucza API — ustaw OPENAI_API_KEY w pliku .env")
        sys.exit(1)

    if not NAZWA_MODELU:
        logger.error("❌ Brak nazwy modelu — ustaw OPENAI_MODEL_NAME w pliku .env")
        sys.exit(1)

    # Ścieżki na podstawie wybranej domeny
    konfiguracja = DOMENY[args.domena]
    plik_wejsciowy = os.path.join(KATALOG_WEJSCIOWY, konfiguracja["input"])
    plik_wynikowy = os.path.join(KATALOG_WYNIKOWY, konfiguracja["output"])

    logger.info(f"=== Pipeline wymagań: domena '{args.domena}' ===")
    logger.info(f"Model generacji: {NAZWA_MODELU_GENERACJI} | Temperatura: {args.temperatura}")
    logger.info(f"Wejście:  {plik_wejsciowy}")
    logger.info(f"Wyjście:  {plik_wynikowy}")

    klient = OpenAI(api_key=API_KEY)
    fragmenty = pobierz_fragmenty_z_txt(plik_wejsciowy)

    if not fragmenty:
        logger.error("Nie znaleziono żadnych fragmentów tekstu do przetworzenia.")
        sys.exit(1)

    logger.info(f"\n📄 Znaleziono {len(fragmenty)} fragmentów do przetworzenia.\n")

    # --- Statystyki ---
    stat_wygenerowano = 0
    stat_odrzucono_schemat = 0
    stat_odrzucono_filtr = 0
    stat_bledy_json = 0
    stat_bledy_api = 0

    wszystkie_wymagania = []

    # Upewnij się, że katalog wynikowy istnieje
    os.makedirs(os.path.dirname(plik_wynikowy), exist_ok=True)

    for i, fragment in enumerate(tqdm(fragmenty, desc="Generowanie wymagań z fragmentów")):
        surowy_wynik = generuj_wymagania_z_fragmentu(
            klient, fragment,
            temperatura=args.temperatura,
            max_prob=args.max_prob
        )

        if not surowy_wynik:
            stat_bledy_api += 1
            time.sleep(2)
            continue

        sparsowany = wyczysc_i_parsuj_json(surowy_wynik)

        if sparsowany is None:
            stat_bledy_json += 1
            time.sleep(2)
            continue

        # Normalizacja: dict → lista jednoelementowa
        if isinstance(sparsowany, dict):
            # Obsługa formatu {"wymagania": [...]} (response_format=json_object)
            if "wymagania" in sparsowany and isinstance(sparsowany["wymagania"], list):
                elementy = sparsowany["wymagania"]
            else:
                elementy = [sparsowany]
        elif isinstance(sparsowany, list):
            elementy = sparsowany
        else:
            stat_bledy_json += 1
            time.sleep(2)
            continue

        for wymaganie in elementy:
            if waliduj_wymaganie(wymaganie):
                # Dodaj kontekst źródłowy dla QLoRA (przycinamy do rozsądnej długości)
                rekord = {
                    "historia_uzytkownika": wymaganie["historia_uzytkownika"],
                    "kryteria_akceptacji": wymaganie["kryteria_akceptacji"],
                    "kontekst_zrodlowy": fragment[:2000]
                }
                wszystkie_wymagania.append(rekord)
                stat_wygenerowano += 1
            else:
                stat_odrzucono_filtr += 1

        # Progresywny zapis po każdym fragmencie (widoczność na bieżąco)
        with open(plik_wynikowy, 'w', encoding='utf-8') as f_out:
            json.dump(wszystkie_wymagania, f_out, ensure_ascii=False, indent=2)
            
        if (i + 1) % 5 == 0:
            logger.info(f"  💾 Zapisano progres: {len(wszystkie_wymagania)} wymagań ({i + 1}/{len(fragmenty)} fragmentów)")

        time.sleep(2)  # Opóźnienie między zapytaniami (rate limit)

    # Finalny zapis
    with open(plik_wynikowy, 'w', encoding='utf-8') as f_out:
        json.dump(wszystkie_wymagania, f_out, ensure_ascii=False, indent=2)

    # --- Raport końcowy ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("📊 RAPORT KOŃCOWY")
    logger.info("=" * 60)
    logger.info(f"  Fragmentów przetworzonych:        {len(fragmenty)}")
    logger.info(f"  ✅ Wymagań wygenerowanych:         {stat_wygenerowano}")
    logger.info(f"  ❌ Odrzuconych (filtr technologiczny/schemat): {stat_odrzucono_filtr}")
    logger.info(f"  ⚠️  Błędów parsowania JSON:        {stat_bledy_json}")
    logger.info(f"  🔴 Błędów API:                     {stat_bledy_api}")
    logger.info(f"  📁 Dane zapisano do: {plik_wynikowy}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()