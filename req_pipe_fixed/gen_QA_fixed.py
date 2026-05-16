import json
import os
import re
import time
from tqdm import tqdm # type: ignore
from openai import OpenAI # type: ignore
from dotenv import load_dotenv

# --- Konfiguracja ---
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

API_KEY = os.getenv("OPENAI_API_KEY", "")

# --- WYBIERZ DOMENĘ (odkomentuj jedną) ---
DOMENA = "uokik"
# DOMENA = "opieka"
# DOMENA = "rynek"

# Ścieżki wejściowe (requirements z oryginalnego pipeline — nie zmieniane)
PLIK_WEJSCIOWY_JSON = os.path.join(
    os.path.dirname(__file__), '..', 'requirement_pipeline', 'requirements', f'req_{DOMENA}.json'
)

# Ścieżki wyjściowe — wszystko do req_pipe_fixed/
QA_DATA_DIR = os.path.join(os.path.dirname(__file__), 'qa_data')
PLIK_WYNIKOWY_QA = os.path.join(QA_DATA_DIR, f'dataset_{DOMENA}.txt')

NAZWA_MODELU = os.getenv("OPENAI_MODEL_NAME", "gpt-5-mini")

# --- Parametry generacji ---
LICZBA_PAR_QA = 4          # ile par QA generować per kryterium (4 = bufor na straty parsowania)
TEMPERATURE = 0.3           # niższe = bardziej deterministyczne, mniej "twórcze"
MIN_PAR_NA_FRAGMENT = 2    # minimalna liczba poprawnych par — jeśli mniej, ponów próbę
MAX_RETRIES_FRAGMENT = 2   # ile razy ponowić generację dla słabego fragmentu

# --- Checkpoint (wznawianie po przerwaniu) ---
CHECKPOINT_FILE = os.path.join(os.path.dirname(__file__), 'qa_data', f'checkpoint_{DOMENA}.json')


def pobierz_fragmenty_z_json(sciezka_pliku):
    """
    Wczytuje req_*.json i tworzy listę fragmentów:
    każdy fragment = historyjka + jedno kryterium akceptacji.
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

    for item in tqdm(dane, desc="Przetwarzanie historyjek użytkownika"):
        user_story = item.get("historia_uzytkownika", "")
        acceptance_criteria = item.get("kryteria_akceptacji", [])

        if not user_story or not acceptance_criteria:
            continue

        for kryterium in acceptance_criteria:
            fragment = f"Historyjka użytkownika: {user_story}\nKryterium akceptacji: {kryterium}"
            wszystkie_fragmenty.append(fragment)

    print(f"Znaleziono {len(wszystkie_fragmenty)} fragmentów (historyjka + kryterium).")
    return wszystkie_fragmenty


def stworz_prompt_generujacy(fragment_tekstu: str, liczba_par: int = LICZBA_PAR_QA) -> str:
    """
    Prompt skupiający pytania na kryterium akceptacji (nie historyjce),
    wymuszający pełne odpowiedzi min. 2 zdania i zakazujący halucynacji.
    """
    return f"""Jesteś ekspertem tworzącym dane treningowe dla systemu RAG (Retrieval-Augmented Generation).
Na podstawie poniższego fragmentu stwórz dokładnie {liczba_par} pary Pytanie-Odpowiedź.

### BEZWZGLĘDNE ZASADY:

1. **Tylko kontekst:** Odpowiedzi MUSZĄ wynikać WYŁĄCZNIE z dostarczonego fragmentu.
   ZAKAZ dodawania technologii, narzędzi, standardów, nazw produktów ani żadnej wiedzy
   spoza fragmentu — nawet jeśli pasuje do tematu.

2. **Pytania o KRYTERIUM akceptacji:** Pytania muszą dotyczyć konkretnego kryterium akceptacji
   (sekcja "Kryterium akceptacji"), a NIE ogólnego opisu historyjki użytkownika.
   Historyjka to tylko kontekst — pytaj o to CO, KIEDY i W JAKI SPOSOB opisuje kryterium.

3. **Pelne odpowiedzi:** Każda odpowiedź musi mieć minimum 2 pełne zdania.
   Rozwiń odpowiedź — wyjaśnij warunki, efekty i zależności opisane w kryterium.
   NIE parafrazuj kryterium dosłownie — wyjaśnij je swoimi słowami na podstawie kontekstu.

4. **Różnorodność pytań** (użyj różnych typów):
   - "Co się stanie gdy..." / "Jaki jest efekt..." (o rezultacie kryterium)
   - "Jakie warunki muszą być spełnione..." / "Kiedy..." (o warunku kryterium)
   - "W jakim celu..." / "Dlaczego..." (o uzasadnieniu biznesowym)
   - "Jakie wymagania..." / "Co jest wymagane..." (o wymaganiach)

5. **Język:** WYŁĄCZNIE po polsku.

6. **Format** — każda para DOKŁADNIE tak:
Pytanie: [pytanie dotyczące kryterium akceptacji]
Odpowiedź: [min. 2 zdania, tylko z kontekstu, bez parafrazowania dosłownego]
---

### PRZYKŁAD POPRAWNY:

Fragment:
Historyjka użytkownika: Jako pracownik UOKiK, chcę mieć dostęp do dwujęzycznej strony.
Kryterium akceptacji: Mając uprawnienia redaktora, Gdy dodam nową informację do BIP, Wtedy widoczna będzie ona zarówno na polskiej, jak i angielskiej wersji strony.

Pytanie: Co się stanie gdy redaktor doda nową informację do Biuletynu Informacji Publicznej?
Odpowiedź: Nowa informacja zostanie opublikowana w obu wersjach językowych strony — polskiej i angielskiej. Redaktor nie musi wykonywać osobnych czynności dla każdej wersji językowej.
---
Pytanie: Jakie uprawnienia są wymagane, aby dodawać informacje do BIP?
Odpowiedź: Wymagane są uprawnienia redaktora. Tylko użytkownik posiadający taką rolę może dodawać nowe informacje, które automatycznie trafiają do obu wersji językowych strony.
---
Pytanie: Dlaczego informacja dodana do BIP powinna pojawiać się w obu wersjach językowych?
Odpowiedź: Celem jest zapewnienie spójności treści dla użytkowników polskojęzycznych i anglojęzycznych. Dzięki temu redaktor zarządza treścią w jednym miejscu, a informacja automatycznie trafia do obu wersji strony.
---

### PRZYKŁAD NIEPOPRAWNY — ZAKAZ:
Pytanie: Kto chce mieć dostęp do strony?   <- pyta o historyjkę, nie kryterium
Odpowiedź: Dostęp chce mieć pracownik UOKiK.  <- tylko 1 zdanie, dosłowna parafraza

### FRAGMENT DO ANALIZY:
{fragment_tekstu}

### Twoja odpowiedź ({liczba_par} pary QA):
"""


def generuj_qa_z_fragmentu(klient, fragment_tekstu):
    """
    Wysyła zapytanie do API OpenAI i zwraca wygenerowane pary QA.
    """
    prompt_systemowy = (
        "Jesteś ekspertem tworzącym dane treningowe dla systemów RAG. "
        "Tworzysz pary Pytanie-Odpowiedź WYŁĄCZNIE na podstawie dostarczonego kontekstu. "
        "Pytania dotyczą kryterium akceptacji, nie historyjki użytkownika. "
        "Każda odpowiedź ma minimum 2 zdania. Odpowiadasz tylko po polsku."
    )

    for proba in range(3):
        try:
            odpowiedz = klient.chat.completions.create(
                model=NAZWA_MODELU,
                messages=[
                    {"role": "system", "content": prompt_systemowy},
                    {"role": "user", "content": stworz_prompt_generujacy(fragment_tekstu)}
                ],
                temperature=TEMPERATURE
            )
            return odpowiedz.choices[0].message.content
        except Exception as e:
            err_str = str(e).lower()
            # Wykryj brak środków / quota exceeded — przerwij natychmiast
            if any(k in err_str for k in ['insufficient_funds', 'quota', 'billing', 'exceeded your current quota']):
                print(f"\n[BRAK SRODKOW] {e}")
                return "__QUOTA_EXCEEDED__"
            print(f"\n[BŁĄD API] {e}")
            if proba < 2:
                print("Ponawiam próbę za 20 sekund...")
                time.sleep(20)
    return None


def parsuj_pary_qa(wynik_generacji: str) -> list:
    """Parsuje surowy output modelu na listę (pytanie, odpowiedź)."""
    pary = []
    oczyszczony = wynik_generacji.strip()
    bloki = [b.strip() for b in oczyszczony.split('---') if b.strip()]
    for blok in bloki:
        dopasowanie = re.search(r"Pytanie:(.*?)\nOdpowiedź:(.*)", blok, re.DOTALL)
        if dopasowanie:
            pytanie = dopasowanie.group(1).strip()
            odpowiedz = dopasowanie.group(2).strip()
            # Min długość: pytanie 10 znaków, odpowiedź 30 znaków (min. 2 zdania)
            if len(pytanie) >= 10 and len(odpowiedz) >= 30:
                pary.append((pytanie, odpowiedz))
    return pary


def wczytaj_checkpoint() -> int:
    """Zwraca indeks fragmentu od którego kontynuować (0 = od początku)."""
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            idx = data.get('ostatni_fragment', -1) + 1
            print(f"Znaleziono checkpoint: wznawianie od fragmentu {idx} (z {data.get('total_fragmentow', '?')})")
            print(f"Dotychczas zapisano: {data.get('zapisane_pary', 0)} par QA")
            return idx
        except Exception:
            pass
    return 0


def zapisz_checkpoint(idx: int, total: int, zapisane: int):
    """Zapisuje postęp do pliku checkpoint."""
    with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
        json.dump({
            'domena': DOMENA,
            'ostatni_fragment': idx,
            'total_fragmentow': total,
            'zapisane_pary': zapisane
        }, f, ensure_ascii=False, indent=2)


def main():
    """Główna funkcja uruchamiająca skrypt z obsługą wznowienia."""
    if not API_KEY:
        print("BŁĄD: Brak klucza API. Sprawdź plik .env (OPENAI_API_KEY).")
        return

    os.makedirs(QA_DATA_DIR, exist_ok=True)

    # Sprawdź czy wznawiamy
    start_idx = wczytaj_checkpoint()
    tryb_zapisu = 'a' if start_idx > 0 else 'w'

    print(f"\n{'='*60}")
    print(f"  gen_QA_fixed.py — domena: {DOMENA.upper()}")
    print(f"  Wejście: {PLIK_WEJSCIOWY_JSON}")
    print(f"  Wyjście: {PLIK_WYNIKOWY_QA}")
    print(f"  Model:   {NAZWA_MODELU}  |  Temp: {TEMPERATURE}  |  QA/kryterium: {LICZBA_PAR_QA}")
    print(f"  Tryb:    {'WZNOWIENIE od fragmentu ' + str(start_idx) if start_idx > 0 else 'NOWY START'}")
    print(f"{'='*60}\n")

    klient = OpenAI(api_key=API_KEY)
    fragmenty = pobierz_fragmenty_z_json(PLIK_WEJSCIOWY_JSON)

    if not fragmenty:
        print("Nie znaleziono żadnych fragmentów do przetworzenia.")
        return

    cel_rekordow = len(fragmenty) * LICZBA_PAR_QA
    fragmenty_do_przetworzenia = fragmenty[start_idx:]

    print(f"Cel łączny:          {cel_rekordow} par QA ({len(fragmenty)} fragmentów x {LICZBA_PAR_QA})")
    print(f"Pozostało do zrobienia: {len(fragmenty_do_przetworzenia)} fragmentów\n")

    zapisane = 0
    pominiete = 0
    quota_exceeded = False

    with open(PLIK_WYNIKOWY_QA, tryb_zapisu, encoding='utf-8') as f_out:

        pbar = tqdm(fragmenty_do_przetworzenia,
                    desc=f"Generowanie QA [{DOMENA}]",
                    initial=start_idx, total=len(fragmenty))

        for i, fragment in enumerate(pbar):
            globalny_idx = start_idx + i
            pbar.set_postfix({"fragment": f"{globalny_idx+1}/{len(fragmenty)}", "zapisano": zapisane})
            pary_fragmentu = []

            # Pierwsza próba generacji
            wynik = generuj_qa_z_fragmentu(klient, fragment)

            # Obsługa braku środków
            if wynik == "__QUOTA_EXCEEDED__":
                print(f"\n[!] Brak środków OpenAI. Zapisuję checkpoint i przerywam.")
                print(f"[!] Aby wznowić — uruchom skrypt ponownie po doładowaniu konta.")
                print(f"[!] Checkpoint: fragment {globalny_idx} z {len(fragmenty)}")
                zapisz_checkpoint(globalny_idx - 1, len(fragmenty), zapisane)
                quota_exceeded = True
                break

            if wynik:
                pary_fragmentu = parsuj_pary_qa(wynik)

            # Retry jeśli za mało par
            if len(pary_fragmentu) < MIN_PAR_NA_FRAGMENT:
                for _ in range(MAX_RETRIES_FRAGMENT):
                    time.sleep(3)
                    wynik_retry = generuj_qa_z_fragmentu(klient, fragment)
                    if wynik_retry == "__QUOTA_EXCEEDED__":
                        quota_exceeded = True
                        break
                    if wynik_retry:
                        nowe_pary = parsuj_pary_qa(wynik_retry)
                        istniejace_pytania = {p for p, _ in pary_fragmentu}
                        for p, o in nowe_pary:
                            if p not in istniejace_pytania:
                                pary_fragmentu.append((p, o))
                                istniejace_pytania.add(p)
                    if len(pary_fragmentu) >= MIN_PAR_NA_FRAGMENT:
                        break

            if quota_exceeded:
                zapisz_checkpoint(globalny_idx - 1, len(fragmenty), zapisane)
                print(f"[!] Przerwano. Wznów od fragmentu {globalny_idx}.")
                break

            if not pary_fragmentu:
                pominiete += 1
            else:
                for tekst_pytania, tekst_odpowiedzi in pary_fragmentu:
                    sformatowany_tekst = (
                        f"Kontekst:\n{fragment}\n\n"
                        f"Pytanie: {tekst_pytania}\n\n"
                        f"Odpowiedź: {tekst_odpowiedzi}\n\n"
                        f"---\n"
                    )
                    f_out.write(sformatowany_tekst)
                    zapisane += 1

            f_out.flush()
            # Checkpoint co 10 fragmentów
            if (globalny_idx + 1) % 10 == 0:
                zapisz_checkpoint(globalny_idx, len(fragmenty), zapisane)

            time.sleep(1.5)

    if not quota_exceeded:
        # Usuń checkpoint po udanym zakończeniu
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)
            print("Checkpoint usunięty (zadanie ukończone).")

        print(f"\n{'='*60}")
        print(f"Gotowe! Domena: {DOMENA.upper()}")
        print(f"   Zapisane pary QA : {zapisane} / {cel_rekordow} (cel)")
        print(f"   Skutecznosc      : {zapisane/cel_rekordow*100:.1f}% celu")
        print(f"   Sr. QA/fragment  : {zapisane/max(len(fragmenty)-pominiete,1):.2f}")
        print(f"   Pominiete fragm. : {pominiete}")
        print(f"   Plik wyjsciowy   : {PLIK_WYNIKOWY_QA}")
        print(f"{'='*60}")
    else:
        print(f"\n{'='*60}")
        print(f"PRZERWANO — brak srodkow OpenAI")
        print(f"   Zapisano do tej pory: {zapisane} par QA")
        print(f"   Checkpoint zapisany: {CHECKPOINT_FILE}")
        print(f"   Po dolodowaniu konta uruchom skrypt ponownie — wznowi od miejsca przerwania.")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
