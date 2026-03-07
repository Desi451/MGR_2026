"""
Skrypt do parsowania plików wymagań (.txt) wygenerowanych przez gen_requirements.py
i konwertowania ich do poprawnego, ujednoliconego formatu JSON.

Pliki wejściowe mają format: wiele tablic JSON oddzielonych separatorem '---',
z niespójnymi kluczami (historia_uzytkownika/user_story, kryteria_akceptacji/acceptance_criteria).

Skrypt:
1. Rozdziela bloki JSON po separatorze '---'
2. Parsuje każdy blok jako JSON
3. Normalizuje klucze do: historia_uzytkownika, kryteria_akceptacji
4. Scala wszystko w jedną tablicę JSON i zapisuje do pliku .json
"""

import json
import os
import re
import sys
from pathlib import Path

# --- Konfiguracja ---
REQUIREMENTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'requirements')

# Lista plików do przetworzenia (bez rozszerzenia)
PLIKI = ['req_opieka', 'req_rynek', 'req_uokik']


def normalizuj_klucze(item: dict) -> dict | None:
    """
    Normalizuje klucze obiektu wymagania do polskich odpowiedników.
    Obsługuje zarówno polskie jak i angielskie nazwy kluczy.
    """
    znormalizowany = {}

    # Normalizacja historyjki użytkownika
    if "historia_uzytkownika" in item:
        znormalizowany["historia_uzytkownika"] = item["historia_uzytkownika"]
    elif "user_story" in item:
        znormalizowany["historia_uzytkownika"] = item["user_story"]
    else:
        print(f"  ⚠️ Brak klucza historyjki użytkownika w obiekcie: {item}")
        return None

    # Normalizacja kryteriów akceptacji
    if "kryteria_akceptacji" in item:
        znormalizowany["kryteria_akceptacji"] = item["kryteria_akceptacji"]
    elif "acceptance_criteria" in item:
        znormalizowany["kryteria_akceptacji"] = item["acceptance_criteria"]
    else:
        print(f"  ⚠️ Brak klucza kryteriów akceptacji w obiekcie: {item}")
        return None

    return znormalizowany


def parsuj_plik_wymagan(sciezka_wejsciowa: str) -> list:
    """
    Parsuje plik .txt z wymaganiami (wiele tablic JSON oddzielonych '---')
    i zwraca jedną ujednoliconą listę obiektów.
    """
    print(f"\n📂 Przetwarzam: {sciezka_wejsciowa}")

    with open(sciezka_wejsciowa, 'r', encoding='utf-8') as f:
        zawartosc = f.read()

    # Dzielenie po separatorze '---'
    bloki = zawartosc.split('---')

    wszystkie_wymagania: list = []
    bloki_ok: int = 0
    bloki_blad: int = 0
    elementy_znormalizowane: int = 0
    elementy_pominiete: int = 0

    for i, blok in enumerate(bloki):
        blok = blok.strip()
        if not blok:
            continue

        try:
            dane = json.loads(blok)
        except json.JSONDecodeError as e:
            bloki_blad += 1  # type: ignore
            # Wyświetl fragment problematycznego bloku
            fragment = blok[:100].replace('\n', ' ')
            print(f"  ❌ Błąd JSON w bloku {i+1}: {e}")
            print(f"     Fragment: {fragment}...")
            continue

        bloki_ok += 1  # type: ignore

        # `dane` powinno być listą obiektów
        if isinstance(dane, list):
            for item in dane:
                znormalizowany = normalizuj_klucze(item)
                if znormalizowany:
                    wszystkie_wymagania.append(znormalizowany)
                    elementy_znormalizowane += 1  # type: ignore
                else:
                    elementy_pominiete += 1  # type: ignore
        elif isinstance(dane, dict):
            # Pojedynczy obiekt zamiast listy
            znormalizowany_dict = normalizuj_klucze(dane)
            if znormalizowany_dict:
                wszystkie_wymagania.append(znormalizowany_dict)
                elementy_znormalizowane += 1  # type: ignore
            else:
                elementy_pominiete += 1  # type: ignore

    print(f"  📊 Statystyki:")
    print(f"     Bloki JSON poprawne: {bloki_ok}")
    print(f"     Bloki JSON z błędami: {bloki_blad}")
    print(f"     Wymagania znormalizowane: {elementy_znormalizowane}")
    print(f"     Wymagania pominięte: {elementy_pominiete}")

    return wszystkie_wymagania


def main():
    """Główna funkcja - przetwarza wszystkie pliki wymagań."""
    print("=" * 60)
    print("  Konwerter plików wymagań .txt -> .json")
    print("=" * 60)

    # Możliwość podania konkretnego pliku jako argument
    if len(sys.argv) > 1:
        pliki_do_przetworzenia = [sys.argv[1]]
    else:
        pliki_do_przetworzenia = PLIKI

    for nazwa_pliku in pliki_do_przetworzenia:
        sciezka_wejsciowa = os.path.join(REQUIREMENTS_DIR, f"{nazwa_pliku}.txt")
        sciezka_wyjsciowa = os.path.join(REQUIREMENTS_DIR, f"{nazwa_pliku}.json")

        if not os.path.exists(sciezka_wejsciowa):
            print(f"\n⚠️ Pominięto — plik nie istnieje: {sciezka_wejsciowa}")
            continue

        wymagania = parsuj_plik_wymagan(sciezka_wejsciowa)

        if not wymagania:
            print(f"  ⚠️ Brak wymagań do zapisania dla: {nazwa_pliku}")
            continue

        # Zapisz do pliku JSON
        with open(sciezka_wyjsciowa, 'w', encoding='utf-8') as f:
            json.dump(wymagania, f, ensure_ascii=False, indent=2)

        print(f"  ✅ Zapisano {len(wymagania)} wymagań do: {sciezka_wyjsciowa}")

    print(f"\n{'=' * 60}")
    print("  Zakończono przetwarzanie.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
