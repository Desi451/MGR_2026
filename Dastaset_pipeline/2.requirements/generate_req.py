import os
import re
import sys
import time
import json
import logging
import argparse
from tqdm import tqdm
from openai import OpenAI, APIConnectionError, RateLimitError, APIStatusError, AuthenticationError
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '..', '.env'))

API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "")
GENERATION_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME_GENERATION", "gpt-4o-mini")

BASE_DIR = os.path.dirname(__file__)
INPUT_DIR = os.path.join(BASE_DIR, '..', '1.pdf', 'output')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

DOMAINS = {
    "opieka_v2": {"input": "opieka_v2.txt", "output": "req_opieka_v2.json"},
    "rynek":  {"input": "rynek.txt",  "output": "req_rynek.json"},
    "uokik": {"input": "uokik.txt",  "output": "req_uokik.json"},
}

RETRYABLE_ERRORS = (APIConnectionError, RateLimitError, APIStatusError)

BANNED_TERMS = {
    "react", "angular", "vue", "svelte", "next.js", "nuxt",
    "spring", "spring boot", "django", "flask", "fastapi", "express",
    "laravel", "rails", "ruby on rails", ".net", "asp.net", "blazor",
    "hibernate", "sequelize", "prisma", "typeorm",
    "sql", "mysql", "mssql", "postgresql", "postgres", "mongodb", "redis",
    "elasticsearch", "cassandra", "oracle", "sqlite", "nosql",
    "javascript", "typescript", "python", "java", "c#", "c++",
    "golang", "rust", "kotlin", "swift", "php", "ruby",
    "microservice", "docker", "kubernetes", "k8s",
    "aws", "azure", "gcp", "lambda",
    "rest api", "graphql", "grpc", "websocket", "rabbitmq", "kafka",
    "ci/cd", "jenkins", "github actions", "terraform",
    "backend", "frontend", "full-stack", "fullstack",
    "framework", "library", "sdk",
    "endpoint", "middleware", "load balancer",
    "html", "html5", "xhtml", "css", "css3", "google analytics", "analytics",
    "search console", "opengraph", "open graph", "snippets", "google snippets",
    "ldap", "active directory", "jwt", "token jwt",
    "utf-8", "utf8", "unicode", "markup validation", "validation service",
    "kodowanie znaków", "wysiwyg"
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(BASE_DIR, "generate_req.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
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

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Functional requirements generator from PDF→TXT documentation"
    )
    parser.add_argument(
        "domain",
        choices=DOMAINS.keys(),
        help="Documentation domain to process (opieka_v2 / rynek / uokik)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Generation temperature (default: 1.0, o1-type models support no other)"
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum number of attempts on an API error (default: 3)"
    )
    return parser.parse_args()


def load_fragments_from_txt(file_path):
    if not os.path.exists(file_path):
        logger.error(f"File '{file_path}' not found.")
        return []

    logger.info(f"Processing text file: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    parts = content.split('=============== END OF PART ===============')

    cleaned_fragments = []
    source_pattern = re.compile(r'<źródło>.*?</źródło>', re.DOTALL)

    for part in tqdm(parts, desc="Cleaning text fragments"):
        cleaned_part = re.sub(r'=============== STRONA.*===============', '', part)
        cleaned_part = re.sub(r'=============== PART \d+/\d+ ===============', '', cleaned_part)
        cleaned_part = source_pattern.sub('', cleaned_part)

        cleaned_part = cleaned_part.replace('\n', ' ').strip()
        cleaned_part = re.sub(r'\s+', ' ', cleaned_part)

        if cleaned_part:
            cleaned_fragments.append(cleaned_part)

    return cleaned_fragments


def build_generation_prompt(text_fragment):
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
ZAKAZANE — zapis kontraktowy, nie wymaganie systemu:
  {{
    "historia_uzytkownika": "Jako Zamawiający, chcę określić czas realizacji etapu I i II umowy, aby zapewnić terminowość.",
    "kryteria_akceptacji": ["Mając podpisaną umowę, Gdy rozpocznie się etap I, Wtedy czas realizacji wynosi 90 dni."]
  }}
  POWÓD ODRZUCENIA: To jest warunek kontraktowy/harmonogramowy, nie przepływ funkcjonalny systemu. Nie opisuje żadnej akcji użytkownika w interfejsie.

ZAKAZANE — subiektywna ocena estetyczna:
  {{
    "historia_uzytkownika": "Jako użytkownik portalu, chcę aby strona miała estetyczny układ elementów, aby korzystanie było przyjemne.",
    "kryteria_akceptacji": ["Mając stronę główną, Gdy ją otworze, Wtedy układ elementów jest estetyczny i przejrzysty."]
  }}
  POWÓD ODRZUCENIA: "Estetyczny" to ocena subiektywna. Kryterium nie opisuje żadnego mierzalnego zachowania systemu, walidacji ani zmiany stanu.

ZAKAZANE — deklaratywny slogan o jakości:
  {{
    "historia_uzytkownika": "Jako kierownik projektu, chcę aby dokumentacja była klarowna i kompletna, aby zapewnić wysoką jakość.",
    "kryteria_akceptacji": ["Mając dokumentację, Gdy ją sprawdzę, Wtedy jest zgodna ze standardami i kompletna."]
  }}
  POWÓD ODRZUCENIA: "Klarowna", "kompletna", "zgodna ze standardami" to hasła marketingowe (wishful thinking). Brak konkretnego przepływu: co użytkownik klika, co system waliduje, jaki komunikat wyświetla.

### Fragment do analizy:
>>>
{text_fragment}
>>>

Odpowiedź (wyłącznie poprawny JSON, tylko po polsku):
"""


def clean_and_parse_json(raw_text):
    if not raw_text:
        return None

    text = raw_text.strip()

    text = re.sub(r'^```(?:json|JSON)?\s*\n?', '', text)
    text = re.sub(r'\n?```\s*$', '', text)
    text = text.strip()

    text = text.lstrip('\ufeff')

    if not text.startswith('[') and not text.startswith('{'):
        match = re.search(r'(\[.*\])', text, re.DOTALL)
        if match:
            text = match.group(1)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired_text = re.sub(r',\s*([\]}])', r'\1', text)
        try:
            return json.loads(repaired_text)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON: {e}")
            logger.warning(f"Received: {raw_text[:200]}...")
            return None


def validate_requirement(requirement):
    if not isinstance(requirement, dict):
        return False

    required_keys = {"historia_uzytkownika", "kryteria_akceptacji"}
    if not required_keys.issubset(requirement.keys()):
        if "user_story" in requirement and "historia_uzytkownika" not in requirement:
            requirement["historia_uzytkownika"] = requirement.pop("user_story")
        if "acceptance_criteria" in requirement and "kryteria_akceptacji" not in requirement:
            requirement["kryteria_akceptacji"] = requirement.pop("acceptance_criteria")

        if not required_keys.issubset(requirement.keys()):
            logger.warning(f"Requirement rejected — missing keys: {requirement.keys()}")
            return False

    if not isinstance(requirement["historia_uzytkownika"], str):
        return False
    if not isinstance(requirement["kryteria_akceptacji"], list):
        return False
    if len(requirement["kryteria_akceptacji"]) < 1:
        return False
    if not all(isinstance(k, str) for k in requirement["kryteria_akceptacji"]):
        return False

    full_text = (
        requirement["historia_uzytkownika"] + " " +
        " ".join(requirement["kryteria_akceptacji"])
    ).lower()

    for term in BANNED_TERMS:
        if re.search(r"(?<!\w)" + re.escape(term), full_text):
            logger.warning(
                f"[FILTER] Requirement rejected — technical term detected: '{term}' "
                f"in: \"{requirement['historia_uzytkownika'][:80]}...\""
            )
            return False

    return True


def save_raw_response(path, fragment, response):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    choice = response.choices[0]
    record = {
        "fragment": fragment,
        "odpowiedz": choice.message.content,
        "finish_reason": choice.finish_reason,
        "model": response.model,
    }
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def generate_requirements_from_fragment(client, text_fragment, raw_file, temperature=1.0, max_attempts=3):
    for attempt in range(max_attempts):
        try:
            kwargs = {
                "model": GENERATION_MODEL_NAME,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_generation_prompt(text_fragment)}
                ]
            }
            
            if temperature != 1.0:
                kwargs["temperature"] = temperature

            response = client.chat.completions.create(**kwargs)

            if not response.choices:
                logger.warning("API returned an empty 'choices' list.")
                return None

            save_raw_response(raw_file, text_fragment, response)
            content = response.choices[0].message.content

            if response.choices[0].finish_reason == "length":
                logger.warning("Response was truncated (token limit).")

            return content

        except AuthenticationError as e:
            logger.error(f"Authentication error (not retrying): {e}")
            return None

        except RETRYABLE_ERRORS as e:
            wait_time = 20 * (2 ** attempt)
            logger.warning(f"API error: {e}")
            if attempt < max_attempts - 1:
                logger.info(f"Retrying, attempt {attempt + 2}/{max_attempts} in {wait_time}s...")
                time.sleep(wait_time)
            else:
                logger.error(f"All {max_attempts} attempts used up for the fragment.")

        except Exception as e:
            logger.error(f"Unexpected error ({type(e).__name__}): {e}")
            return None

    return None


def main():
    args = parse_arguments()

    if not API_KEY:
        logger.error("Missing API key — set OPENAI_API_KEY in the .env file")
        sys.exit(1)

    if not MODEL_NAME:
        logger.error("Missing model name — set OPENAI_MODEL_NAME in the .env file")
        sys.exit(1)

    config = DOMAINS[args.domain]
    input_file = os.path.join(INPUT_DIR, config["input"])
    output_file = os.path.join(OUTPUT_DIR, config["output"])
    raw_file = os.path.join(OUTPUT_DIR, "surowe", f"req_{args.domain}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")

    logger.info(f"=== Requirements pipeline: domain '{args.domain}' ===")
    logger.info(f"Generation model: {GENERATION_MODEL_NAME} | Temperature: {args.temperature}")
    logger.info(f"Input:   {input_file}")
    logger.info(f"Output:  {output_file}")

    client = OpenAI(api_key=API_KEY)
    fragments = load_fragments_from_txt(input_file)

    if not fragments:
        logger.error("No text fragments to process.")
        sys.exit(1)

    logger.info(f"\nFound {len(fragments)} fragments to process.\n")

    stat_generated = 0
    stat_rejected_schema = 0
    stat_rejected_filter = 0
    stat_json_errors = 0
    stat_api_errors = 0

    all_requirements = []

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    for i, fragment in enumerate(tqdm(fragments, desc="Generating requirements from fragments")):
        raw_result = generate_requirements_from_fragment(
            client, fragment, raw_file,
            temperature=args.temperature,
            max_attempts=args.max_attempts
        )

        if not raw_result:
            stat_api_errors += 1
            time.sleep(2)
            continue

        parsed = clean_and_parse_json(raw_result)

        if parsed is None:
            stat_json_errors += 1
            time.sleep(2)
            continue

        if isinstance(parsed, dict):
            if "wymagania" in parsed and isinstance(parsed["wymagania"], list):
                items = parsed["wymagania"]
            else:
                items = [parsed]
        elif isinstance(parsed, list):
            items = parsed
        else:
            stat_json_errors += 1
            time.sleep(2)
            continue

        for requirement in items:
            if validate_requirement(requirement):
                record = {
                    "historia_uzytkownika": requirement["historia_uzytkownika"],
                    "kryteria_akceptacji": requirement["kryteria_akceptacji"],
                    "kontekst_zrodlowy": fragment[:2000]
                }
                all_requirements.append(record)
                stat_generated += 1
            else:
                stat_rejected_filter += 1

        with open(output_file, 'w', encoding='utf-8') as f_out:
            json.dump(all_requirements, f_out, ensure_ascii=False, indent=2)
            
        if (i + 1) % 5 == 0:
            logger.info(f"  Progress saved: {len(all_requirements)} requirements ({i + 1}/{len(fragments)} fragments)")

        time.sleep(2)

    with open(output_file, 'w', encoding='utf-8') as f_out:
        json.dump(all_requirements, f_out, ensure_ascii=False, indent=2)

    logger.info("")
    logger.info("=" * 60)
    logger.info("FINAL REPORT")
    logger.info("=" * 60)
    logger.info(f"  Fragments processed:            {len(fragments)}")
    logger.info(f"  Requirements generated:         {stat_generated}")
    logger.info(f"  Rejected (technology filter/schema): {stat_rejected_filter}")
    logger.info(f"  JSON parsing errors:            {stat_json_errors}")
    logger.info(f"  API errors:                     {stat_api_errors}")
    logger.info(f"  Data saved to: {output_file}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()