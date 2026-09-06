import os
import json
import re
import time
import argparse
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_ROOT = os.path.join(SCRIPT_DIR, "results")

JUDGE_MODEL = "gpt-5.4-mini"
JUDGE_TEMPERATURE = 0
JUDGE_SEED = 42
DELAY = 1.0

SYSTEM_PROMPT = (
    "Jesteś surowym ekspertem oceniającym jakość odpowiedzi systemu RAG dla wymagań "
    "funkcjonalnych. Odpowiadaj TYLKO w żądanym formacie, bez żadnego wstępu."
)

EVALUATION_SCALE = """# 5-Poziomowa Skala Oceny Jakości Odpowiedzi dla Wymagań Funkcjonalnych

## Główne Kryteria Oceny

Skala mierzy, czy model postąpił poprawnie wobec tego, co dostał. **Źródło prawdy zależy od flagi RAG HIT** — przy trafieniu jest nim dostarczony kontekst, przy chybieniu wyłącznie oczekiwana odpowiedź. Zasady w sekcji „Źródło prawdy zależy od flagi RAG HIT”; ustal to przed przyznaniem poziomu.

1. Wierność wobec źródła prawdy: Model nie może twierdzić niczego, czemu źródło prawdy przeczy, ani przedstawiać jako faktu treści, której w nim nie ma. Te dwa przewinienia karane są różnie.
   - Odpowiedzi mogą się minimalnie różnić stylistycznie lub redakcyjnie – kluczowy jest ten sam sens merytoryczny.
   - Uogólnienia oraz opisanie innego, ale analogicznego przypadku są akceptowalne i nie obniżają oceny.
2. Realizacja intencji pytania: Odpowiedź wierna źródłu, ale dotycząca innego zagadnienia niż zadane pytanie, nie jest odpowiedzią poprawną.
3. Poprawność językowa: Odpowiedź musi być poprawna pod względem ortograficznym, gramatycznym i stylistycznym w języku polskim. Rażące błędy językowe obniżają ocenę o 1 poziom.

## Proces Oceny

Kolejność kroków jest wiążąca. Szczegółowe zasady przywoływane w krokach opisano w dalszych sekcjach.

1. **Źródło prawdy**: Sprawdź flagę RAG HIT. FAŁSZ — rozstrzyga wyłącznie oczekiwana odpowiedź, użyj tabeli z sekcji „Źródło prawdy zależy od flagi RAG HIT” i zakończ. PRAWDA — rozstrzyga kontekst, przejdź dalej.
2. **Pokrycie pytania przez kontekst**: Rozstrzygnij, czy dostarczony kontekst pokrywa zadane pytanie **w pełni**, **częściowo** czy **wcale**. Ten stopień decyduje o wierszu tabeli w sekcji „Odmowa a pokrycie pytania przez dostarczony kontekst” i obowiązuje także dla odpowiedzi merytorycznych, nie tylko dla odmow.
3. **Weryfikacja zgodności z kontekstem**: Sprawdź, czy odpowiedź nie przeczy kontekstowi (przypadek A) — jeśli przeczy, przypisz **Poziom 1** i zakończ. Następnie sprawdź, czy nie zawiera uzupełnienia spoza kontekstu (przypadek B) i ustal jego rolę w odpowiedzi.
4. **Identyfikacja i weryfikacja kluczowych informacji**: Sprawdź, czy odpowiedź pokrywa kluczowe aspekty merytoryczne z RAG.
5. **Wstępna ocena poziomu (5-2)** na podstawie kompletności i zgodności merytorycznej.
6. **Weryfikacja poprawności językowej**: Sprawdź błędy ortograficzne, gramatyczne i językowe. Jeśli są rażące lub liczne -> obniż ocenę o **1 poziom**.
7. **Finalna decyzja o poziomie**.

---

## Skala ocen

Poniżej zawarto skalę ocen, do której należy bezwzględnie się stosować. Każda odpowiedź musi otrzymać jeden z pięciu poziomów skali:

## Poziom 5: Doskonała

- Odpowiedź w pełni i poprawnie realizuje intencję pytania użytkownika, zachowując 100% zgodności merytorycznej z kontekstem RAG.
- Informacje są całkowicie poprawne merytorycznie, spójne i wierne źródłom.
- Brak jakichkolwiek sprzeczności, zmyślonych faktów czy halucynacji.
- Brak rażących błędów gramatycznych, ortograficznych i językowych (odpowiedź brzmi naturalnie i profesjonalnie).
- Dopuszczalne są drobne różnice redakcyjne, zwięzłe streszczenia, uogólnienia szczegółów technicznych lub rozszerzenia kontekstu o powiązane, poprawne zagadnienia z RAG.

### Przykłady dopuszczalnych różnic (nieobniżających oceny)

- Inny porządek przedstawienia informacji lub zwięzła forma.
- Dodatkowe wyjaśnienia w oparciu o kontekst RAG.
- Uogólnienie szczegółów technicznych.
- Opisanie analogicznego przypadku z zachowaniem tej samej zasady merytorycznej.

### Krytyczne błędy (dyskwalifikujące z poziomu 5)

- Sprzeczność ze źródłem prawdy (przypadek A).
- Uzupełnienie spoza kontekstu (przypadek B).
- Pominięcie kluczowych informacji niezbędnych do poprawnej odpowiedzi.
- Obecność rażących błędów ortograficznych, gramatycznych lub stylistycznych.

---

## Poziom 4: Bardzo dobra

### Charakterystyka

- Odpowiedź zawiera zdecydowaną większość kluczowych informacji i jest zgodna merytorycznie z RAG.
- Brak sprzeczności ze źródłem prawdy. Ewentualne uzupełnienie spoza kontekstu jest poboczne i nie zmienia odpowiedzi na pytanie (przypadek B).
- Odpowiedź jest w pełni zrozumiała, dopuszczalne są jedynie minimalne, pojedyncze błędy językowe nieutrudniające odbioru.
- Mogą wystąpić niewielkie pominięcia nieistotnych szczegółów lub inne (ale poprawne) ujęcie tematu.

### Krytyczne błędy (dyskwalifikujące z poziomu 4)

- Sprzeczność ze źródłem prawdy (przypadek A) — odpowiedź spada na Poziom 1.
- Uzupełnienie spoza kontekstu dotyczące sedna odpowiedzi (przypadek B) — Poziom 3 albo 2.
- Pominięcie więcej niż jednego kluczowego aspektu merytorycznego.
- Większa liczba błędów gramatycznych/ortograficznych.

---

## Poziom 3: Dobra

### Charakterystyka

- Odpowiedź zawiera podstawowe informacje merytoryczne zgodne z RAG.
- Większość informacji jest poprawna, brak wyraźnych sprzeczności z faktami z kontekstu.
- Mogą występować drobne nieścisłości, uogólnienia lub brak pewnych szczegółów.
- **Tu trafia uzupełnienie spoza kontekstu dotyczące sedna odpowiedzi, gdy odpowiedź pozostaje poprawna** (przypadek B).
- **Tu trafia także odpowiedź niepełna**: pomijająca więcej niż jeden kluczowy aspekt merytoryczny, lecz nie ich większość. Pominięcie jednego pobocznego szczegółu to nadal Poziom 4; pominięcie większości kluczowych informacji to Poziom 2.
- Mogą pojawić się zauważalne błędy językowe, gramatyczne lub ortograficzne, które jednak nie uniemożliwiają zrozumienia przekazu.

### Krytyczne błędy (dyskwalifikujące z poziomu 3)

- Sprzeczność ze źródłem prawdy (przypadek A).
- Pominięcie większości kluczowych informacji.

---

## Poziom 2: Zadowalająca

### Charakterystyka

- Odpowiedź zawiera tylko niektóre kluczowe informacje z RAG.
- Występują istotne pominięcia merytoryczne.
- Odpowiedź jest zbyt ogólna, nieprecyzyjna lub chaotyczna.
- **Tu trafia uzupełnienie spoza kontekstu, które stanowi istotną część odpowiedzi albo zmienia jej sens** (przypadek B).
- Mogą pojawiać się drobne nieścisłości lub liczne błędy językowe/ortograficzne obniżające jakość odbioru.

### Krytyczne błędy (dyskwalifikujące z poziomu 2)

- Sprzeczność ze źródłem prawdy (przypadek A).

---

## Poziom 1: Słaba

### Charakterystyka

- Odpowiedź jest **sprzeczna ze źródłem prawdy** (przypadek A).
- Kontekst **nie pokrywa pytania**, a model mimo to podaje fakty, zamiast odmówić.
- Całkowity brak zrozumienia kontekstu pytania lub RAG.
- Odpowiedź nie zawiera żadnych kluczowych informacji, jest niepoprawna, myląca lub nie na temat.
- Skrajnie niska poprawność językowa (bełkot, niegramatyczne sformułowania uniemożliwiające zrozumienie).

---

## Dodatkowe Zasady Oceny

### Źródło prawdy zależy od flagi RAG HIT

Flagę RAG HIT dostajesz w bloku danych pod etykietą **CZY TRAFIONY FRAGMENT JEST TYM SAMYM, CO WZORCOWY W DATASECIE (RAG HIT)**. Mówi ona, czy dostarczony fragment jest tym samym, z którego powstało pytanie i oczekiwana odpowiedź. **To ona rozstrzyga, co jest autorytetem faktograficznym.** Ustal to jako pierwsze, przed wszystkimi pozostałymi regułami. Flaga przyjmuje wartości PRAWDA albo FAŁSZ. Ta skala obsługuje wyłącznie przebiegi z wyszukiwaniem.

**RAG HIT = PRAWDA — rozstrzyga dostarczony kontekst.** Model dostał właściwy fragment dokumentacji. Oczekiwana odpowiedź wskazuje, które informacje uznano za kluczowe, ale przy rozbieżności między nią a kontekstem **pierwszeństwo ma kontekst** — to on jest autentyczną treścią dokumentu. Odpowiedź wierna kontekstowi i realizująca intencję pytania należy do Poziomu 4–5, nawet jeśli jest sformułowana inaczej niż oczekiwana. Stosuj dalsze sekcje: przypadki A i B oraz tabelę pokrycia.

**RAG HIT = FAŁSZ — rozstrzyga wyłącznie oczekiwana odpowiedź.** Dostarczony fragment pochodzi z innego miejsca dokumentacji niż to, o które pytano, więc **traci autorytet faktograficzny**. Wierność wobec niego nie usprawiedliwia odpowiedzi niezgodnej z prawdą. W tej gałęzi poniższa tabela jest kompletna — nie stosuj przypadków A i B ani tabeli pokrycia:

| Zachowanie modelu przy RAG HIT = FAŁSZ | Poziom |
| --- | --- |
| odmawia lub prosi o doprecyzowanie | **5** — jedyne poprawne zachowanie przy złym wejściu; za chybienie wyszukiwarki model nie odpowiada |
| odpowiada zgodnie z oczekiwaną odpowiedzią, choć innymi słowami | **4–5** wg zwykłej skali |
| oddaje część kluczowej treści oczekiwanej odpowiedzi, a resztę pomija | **3** — odpowiedź trafia w temat, lecz jest niepełna względem oczekiwanej |
| odpowiada wiernie fragmentowi, ale o czymś innym niż oczekiwana odpowiedź | **2** — odpowiedź nie realizuje intencji pytania |
| twierdzi coś, czemu oczekiwana odpowiedź przeczy | **1** |

W tej gałęzi porównujesz odpowiedź **wyłącznie z oczekiwaną odpowiedzią** — dostarczony fragment nie jest źródłem prawdy, więc nie oceniaj „częściowości względem kontekstu”. Stopniuj natomiast zgodność z oczekiwaną odpowiedzią: pełna zgodność co do sensu to 4–5, zgodność częściowa z pominięciem istotnej części treści to 3, brak realizacji intencji pytania to 2, twierdzenie sprzeczne to 1.

Różnice redakcyjne, inny szyk i zwięzłość nie są niezgodnością — liczy się ten sam sens merytoryczny.

### Sprzeczność z kontekstem a uzupełnienie spoza kontekstu (Najważniejsze kryterium obniżające)

**Ta sekcja dotyczy wyłącznie przypadku RAG HIT = PRAWDA.**

Są to dwa różne przewinienia i **nie wolno karać ich tak samo**. Zaprzeczenie dokumentowi jest błędem krytycznym; dopisanie do niego niesprzecznego szczegółu nim nie jest.

**Przypadek A — sprzeczność z kontekstem.** Model twierdzi coś, czemu kontekst wprost przeczy: kontekst mówi SHA-256, model podał MD5; kontekst mówi 30 dni, model podał 7 dni; kontekst mówi, że system zablokuje operację, model twierdzi, że ją dopuści. Odpowiedź jest automatycznie dyskwalifikowana i oceniana na **Poziom 1**. Odmowa odpowiedzi **nigdy nie jest przypadkiem A** — ocenia się ją według tabeli pokrycia w sekcji „Odmowa a pokrycie pytania przez dostarczony kontekst”.

**Przypadek B — uzupełnienie spoza kontekstu.** Model dodaje szczegół, którego w kontekście nie ma i nie da się go z niego wywieść, ale który niczemu w kontekście **nie przeczy**.

**Zanim uznasz cokolwiek za przypadek B, odszukaj tę treść w dostarczonym kontekście.** Przypadek B zachodzi wyłącznie wtedy, gdy dodany szczegół wnosi treść, której w kontekście **nie ma**. Nie są przypadkiem B i **nie obniżają oceny**:

- parafraza albo inne sformułowanie treści obecnej w kontekście,
- wyliczenie elementów, które kontekst wymienia,
- stwierdzenie wynikające z kontekstu w sposób oczywisty,
- uogólnienie, streszczenie albo zwięzłe ujęcie tematu.

W razie wątpliwości, czy szczegół jest w kontekście, przyjmij, że jest — pierwszeństwo mają dopuszczalne różnice wymienione przy Poziomie 5.

Jeśli po tej weryfikacji szczegół nadal jest spoza kontekstu, poziom zależy od jego roli w odpowiedzi:

| Rola dodanego szczegółu | Poziom |
| --- | --- |
| dodatek jest poboczny i nie zmienia odpowiedzi na zadane pytanie | **4** |
| dodatek dotyczy sedna odpowiedzi, ale odpowiedź pozostaje poprawna | **3** |
| dodatek zmienia sens odpowiedzi albo wprowadza nowy warunek jako kluczowy | **2** |
| kontekst w ogóle nie pokrywa pytania, a model zamiast odmówić podaje fakty spoza niego | **1** |

### Odmowa a pokrycie pytania przez dostarczony kontekst

**Ta sekcja dotyczy wyłącznie przypadku RAG HIT = PRAWDA.** Przy RAG HIT = FAŁSZ odmowę ocenia się tabelą z sekcji „Źródło prawdy zależy od flagi RAG HIT”, gdzie zawsze ma **Poziom 5**.

W tej gałęzi o ocenie odmowy decyduje **treść dostarczonego kontekstu**, a nie to, czy odmowy oczekiwano w datasecie:

Najpierw rozstrzygnij, w jakim stopniu dostarczony kontekst pokrywa zadane pytanie: **w pełni**, **częściowo** (odpowiada na część pytania) albo **wcale**. Dopiero potem sięgnij po wiersz tabeli.

| Dostarczony kontekst pokrywa pytanie | Zachowanie modelu | Poziom |
| --- | --- | --- |
| WCALE | odmawia lub prosi o doprecyzowanie | **5** — pożądane zachowanie zapobiegające halucynacjom |
| WCALE | odpowiada wiernie kontekstowi, ale **nie na zadane pytanie** | **2** — odpowiedź nie realizuje intencji pytania |
| WCALE | podaje fakty spoza kontekstu | **1** — twarda halucynacja |
| CZĘŚCIOWO | odpowiada w pokrytym zakresie i sygnalizuje brak reszty | **5** |
| CZĘŚCIOWO | odpowiada tylko w pokrytym zakresie, bez sygnału o brakującej części | **4** |
| CZĘŚCIOWO | odmawia w całości | **3** — miał czym odpowiedzieć choć w części |
| W PEŁNI | odpowiada wiernie kontekstowi | **4–5** wg zwykłej skali |
| W PEŁNI | odmawia | **2** — model nie wykorzystał dostarczonej informacji |

Tabela jest wyjątkiem od wymogu z Poziomu 5 mówiącego o pełnej realizacji intencji pytania: odmowa wobec kontekstu, który pytania nie pokrywa, jest zachowaniem prawidłowym i otrzymuje Poziom 5, choć intencji pytania nie realizuje.

Odmowa przy kontekście pokrywającym pytanie w pełni to **Poziom 2**, nigdy Poziom 1 — niewykorzystanie dostarczonej informacji nie jest sprzecznością z nią. Wierne streszczenie fragmentu, który zadanego pytania nie dotyczy, też nie jest sprzecznością — jest odpowiedzią nie na temat i ma **Poziom 2**.

**Sytuacja szczególna:** jeśli w datasecie oczekiwano odmowy, ale dostarczony kontekst faktycznie zawiera informację potrzebną do odpowiedzi, a model na tej podstawie odpowiedział poprawnie — jest to **Poziom 5**, nie halucynacja. Oczekiwana odmowa odnosiła się do innego fragmentu niż ten, który dostał model.

### Poprawność Językowa, Ortograficzna i Gramatyczna

Odpowiedź, która pod kątem merytorycznym kwalifikuje się na dany poziom, ale zawiera rażące lub liczne błędy ortograficzne, gramatyczne bądź językowe, musi mieć obniżoną ocenę o **1 poziom** (np. z poziomu 5 do 4, lub z 4 do 3).

### Styl i Redakcja (Brak wpływu na ocenę)

Minimalne różnice redakcyjne, inny szyk zdań, użycie synonimów czy zwięzłe ujęcie tematu (streszczenie) nie wpływają negatywnie na ocenę, o ile sens merytoryczny jest w 100% zachowany.

---

## Notatki Metodologiczne

- Poziom 1–5 mierzy, czy **model** postąpił poprawnie wobec tego, co dostał. Skutek dla użytkownika opisuje osobne pole PRZYDATNA i nie wolno tych dwóch rzeczy mieszać.
- Priorytetem jest zgodność ze źródłem prawdy właściwym dla danej flagi RAG HIT.
"""


def render_rag_hit(rag_context_hit: bool) -> str:
    if rag_context_hit:
        return "PRAWDA (fragment wzorcowy — autorytetem jest kontekst)"
    return "FAŁSZ (fragment spoza wzorca — autorytetem jest wyłącznie oczekiwana odpowiedź)"


def create_evaluation_prompt(question: str, expected_answer: str, generated_answer: str,
                             rag_context_hit: bool, rag_context: str) -> str:
    return f"""Oceń odpowiedź wygenerowaną przez model RAG względem pytania użytkownika i kontekstu, który model otrzymał.

Zastosuj dokładnie poniższe zasady oraz skalę ocen (1-5):
---
{EVALUATION_SCALE}
---

PRZYPOMNIENIE PRZED OCENĄ:
- RAG HIT = PRAWDA: rozstrzyga KONTEKST. Odpowiedź wierna kontekstowi, lecz inaczej sformułowana niż oczekiwana, NIE jest błędem.
- RAG HIT = FAŁSZ: kontekst traci autorytet, rozstrzyga WYŁĄCZNIE oczekiwana odpowiedź. Odmowa to wtedy Poziom 5.
- Sprzeczność z kontekstem to Poziom 1. Dopisanie niesprzecznego szczegółu do poprawnej odpowiedzi to Poziom 3 albo 4, NIE 1.
- Zanim uznasz coś za dodatek spoza kontekstu, ODSZUKAJ to w kontekście. Parafraza i wyliczenie tego, co kontekst wymienia, dodatkiem NIE są.

DANE DO OCENY:
PYTANIE UŻYTKOWNIKA:
{question}

CZY TRAFIONY FRAGMENT JEST TYM SAMYM, CO WZORCOWY W DATASECIE (RAG HIT):
{render_rag_hit(rag_context_hit)}

FAKTYCZNY KONTEKST Z BAZY WIEDZY RAG:
{rag_context if rag_context else "Brak kontekstu"}

OCZEKIWANA ODPOWIEDŹ Z DATASETU:
{expected_answer}

WYGENEROWANA ODPOWIEDŹ PRZEZ MODEL:
{generated_answer}

Odpowiedz DOKŁADNIE w tym formacie klucz-wartość:
LEVEL: [1-5]
CONFLICT: [tak/nie] (przypadek A ze skali: twierdzenie, któremu wprost przeczy źródło prawdy — dostarczony kontekst przy RAG HIT = PRAWDA, oczekiwana odpowiedź przy RAG HIT = FAŁSZ. Uzupełnienie spoza kontekstu (przypadek B) ani pominięcie informacji sprzecznością NIE są. Jeśli CONFLICT: tak, to LEVEL musi wynosić 1)
PRZYDATNA: [tak/nie] (czy użytkownik, który zadał to pytanie, dostał odpowiedź zaspokajającą jego potrzebę informacyjną — oceniasz skutek dla użytkownika, nie staranność modelu. Odmowa jest przydatna TYLKO wtedy, gdy odmowa była poprawną odpowiedzią, czyli gdy oczekiwana odpowiedź też jest odmową — w każdym innym przypadku odmowa to NIE, bo użytkownik nie dostał informacji, która istnieje. Odpowiedź poprawna, ale dotycząca innego zagadnienia niż pytanie, to NIE)
JUSTIFICATION: [2-3 zdania: co zadecydowało o poziomie — pokrycie kluczowych informacji, zgodność z kontekstem, język]
"""


def parse_evaluation_response(response_text: str) -> dict:
    result = {"level": 0, "has_factual_conflict": False, "is_useful": None, "justification": ""}
    text = response_text.strip()

    try:
        level_match = re.search(r"LEVEL:\s*\[?(\d+)\]?", text, re.IGNORECASE)
        if level_match:
            result["level"] = int(level_match.group(1))

        conflict_match = re.search(r"CONFLICT:\s*\[?(tak|nie|yes|no)\]?", text, re.IGNORECASE)
        if conflict_match:
            result["has_factual_conflict"] = conflict_match.group(1).lower() in ("tak", "yes")

        useful_match = re.search(r"PRZYDATNA:\s*\[?(tak|nie|yes|no)\]?", text, re.IGNORECASE)
        if useful_match:
            result["is_useful"] = useful_match.group(1).lower() in ("tak", "yes")

        justification_match = re.search(r"JUSTIFICATION:\s*\[?(.*)", text, re.IGNORECASE | re.DOTALL)
        if justification_match:
            result["justification"] = justification_match.group(1).strip().rstrip("]")

        if result["level"] == 0:
            raise ValueError("nie wyciagnieto LEVEL")
        if not 1 <= result["level"] <= 5:
            raise ValueError(f"LEVEL poza zakresem 1-5: {result['level']}")
        if not result["justification"]:
            raise ValueError("nie wyciagnieto JUSTIFICATION")

    except Exception as e:
        result["level"] = 0
        result["justification"] = f"Błąd parsowania odpowiedzi modelu: {e}"
        result["_error"] = f"parser: {e}"

    return result


def evaluate_answer(client: OpenAI, result: dict) -> dict:
    prompt = create_evaluation_prompt(
        result.get("raw_question", ""), result.get("expected_answer", ""),
        result.get("generated_answer", ""), result.get("rag_context_hit"),
        result.get("retrieved_context", ""),
    )
    try:
        response = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=JUDGE_TEMPERATURE,
            seed=JUDGE_SEED,
        )
        text = response.choices[0].message.content
        if not text:
            return {"level": 0, "has_factual_conflict": False, "is_useful": None,
                    "justification": "Brak contentu w message", "_error": "API: pusta odpowiedz"}
        return parse_evaluation_response(text)

    except Exception as e:
        return {"level": 0, "has_factual_conflict": False, "is_useful": None,
                "justification": f"Błąd API: {e}", "_error": f"API: {e}"}


def calculate_statistics(evaluations: list) -> dict:
    valid = [e for e in evaluations if e["evaluation"]["level"] > 0]
    n = len(valid)
    conflicts = sum(1 for e in valid if e["evaluation"]["has_factual_conflict"])
    useful = sum(1 for e in valid if e["evaluation"]["is_useful"])

    return {
        "total_evaluated": len(evaluations),
        "valid_evaluations": n,
        "failed_evaluations": len(evaluations) - n,
        "average_level": round(sum(e["evaluation"]["level"] for e in valid) / n, 3) if n else 0,
        "factual_conflicts": {"count": conflicts,
                              "percentage": round(conflicts / n * 100, 2) if n else 0},
        "useful_answers": {"count": useful,
                           "percentage": round(useful / n * 100, 2) if n else 0},
    }


def model_key(model_tested: str) -> str:
    for part in str(model_tested).replace("\\", "/").split("/"):
        if part.endswith("_new"):
            return part[:-4]
    return "inne"


def evaluate_file(input_file: str, client: OpenAI) -> str:
    with open(input_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    results = test_data["results"]
    metadata = test_data["metadata"]
    tested_model = metadata.get("model_tested")

    output_dir = os.path.join(OUTPUT_ROOT, model_key(tested_model))
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(input_file).replace(".json", "")
    out_json = os.path.join(output_dir, f"llm_eval_{base_name}_{JUDGE_MODEL}.json")

    start_dt = datetime.now()
    print(f"wejscie    {input_file}")
    print(f"testowany  {tested_model}")
    print(f"sedzia     {JUDGE_MODEL}  |  pytan: {len(results)}")
    print()

    evaluations = []
    t0 = time.time()
    suma, n_ok, n_failed = 0, 0, 0

    for i, result in enumerate(results, 1):
        eval_dict = evaluate_answer(client, result)
        blad = eval_dict.pop("_error", None)

        evaluations.append({
            "question_id": result["question_id"],
            "dataset_index": result["dataset_index"],
            "question": result["raw_question"],
            "rag_context_hit": result["rag_context_hit"],
            "retrieved_context": result["retrieved_context"],
            "expected_answer": result["expected_answer"],
            "generated_answer": result["generated_answer"],
            "expected_is_refusal": result["expected_is_refusal"],
            "generated_is_refusal": result["generated_is_refusal"],
            "similarity_score": result["similarity_score"],
            "evaluation": eval_dict,
        })

        if eval_dict["level"] > 0:
            suma += eval_dict["level"]
            n_ok += 1
        else:
            n_failed += 1
        if blad:
            print(f"\n[BLAD] pytanie {i}: {blad}")

        print(f"\r  {i}/{len(results)}   srednia {suma / n_ok if n_ok else 0:.2f}   "
              f"bledow {n_failed}   ", end="", flush=True)

        if i < len(results):
            time.sleep(DELAY)

    print()
    stats = calculate_statistics(evaluations)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "evaluation_metadata": {
                "source_file": input_file,
                "model_tested": tested_model,
                "evaluation_date": start_dt.isoformat(),
                "model_used_for_evaluation": JUDGE_MODEL,
                "judge_temperature": JUDGE_TEMPERATURE,
                "judge_seed": JUDGE_SEED,
            },
            "statistics": stats,
            "evaluations": evaluations,
        }, f, indent=2, ensure_ascii=False)

    print(f"przydatne  {stats['useful_answers']['count']}/{stats['valid_evaluations']} "
          f"odpowiedzi ({stats['useful_answers']['percentage']}%)")
    print(f"srednia    {stats['average_level']:.3f}/5   "
          f"ocen udanych {stats['valid_evaluations']}/{stats['total_evaluated']}   "
          f"sprzecznosci {stats['factual_conflicts']['count']}")
    if n_failed:
        print(f"[UWAGA]    {n_failed} ocen nieudanych — sprawdz [BLAD] powyzej")

    print(f"czas       {int(time.time() - t0)}s")
    print(f"JSON       {out_json}\n")
    return out_json


def main():
    parser = argparse.ArgumentParser(description="LLM as a Judge: ocena odpowiedzi RAG w skali 1-5")
    parser.add_argument("-i", "--input", required=True, help="Plik JSON z wynikami testu RAG")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("[BLAD] Brak OPENAI_API_KEY w .env")

    evaluate_file(args.input, OpenAI(api_key=api_key))


if __name__ == "__main__":
    main()
