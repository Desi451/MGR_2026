# -*- coding: utf-8 -*-
"""
Wizualizacja wyników ewaluacji LLM-as-a-Judge (analytics/evaluation_results).
Komplet: 3 modele (Bielik-11B, PLLuM-8B, EuroLLM-9B) × 3 domeny (uokik, rynek, opieka_v2).

Źródło: llm_eval_test_{domena}_rag_*.json produkowane przez
analytics/TestDatasetOpenAi/evaluate_with_scale_openai.py.

Wykresy:
  7. Średnia ocena jakościowa (skala 1-5) per model × domena
  9. Odsetek odpowiedzi ze sprzecznością faktograficzną

Ocen jeszcze nie ma — raporty z evaluation_results dotyczą zestawu v7, a nie siatki ablacji
learning rate (§3 model_training/STATUS_SIATKA_LR.md), więc EVAL_BASE_DIR jest pusty i oba
wykresy są pomijane z komunikatem. Uzupełnienie ścieżki wystarcza, żeby zaczęły się generować.

Style, paleta i pomocniki wykresów są współdzielone z generate_graphs.py.
"""

import json
import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt

from generate_graphs import (
    OUTPUT_DIR,
    DOMAINS,
    DOMAIN_LABELS,
    draw_grouped_bars,
    model_series,
)

# ─── KONFIGURACJA ───────────────────────────────────────────────────────────

# Katalog raportów sędziego. Puste = brak ocen, wykresy 7 i 9 pomijane.
EVAL_BASE_DIR = ""

# Etykieta modelu → podkatalog w evaluation_results
EVAL_DIRS = {
    "Bielik-11B": "bielik",
    "PLLuM-8B": "pllum",
    "EuroLLM-9B": "eurollm",
}


# ─── WCZYTYWANIE ────────────────────────────────────────────────────────────

def load_evaluation_file(filepath):
    """Wczytuje raport LLM-as-a-Judge i spłaszcza oceny do list roboczych."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries = []
    for item in data.get("evaluations", []):
        evaluation = item.get("evaluation", {})
        level = evaluation.get("level", 0)
        if level < 1:
            continue  # ocena nieudana (błąd API / parsowania) — nie zaburza statystyk
        entries.append({
            "level": level,
            "conflict": bool(evaluation.get("has_factual_conflict")),
            "similarity": item.get("similarity_score"),
            "rag_hit": item.get("rag_context_hit"),
        })

    return {
        "path": filepath,
        "metadata": data.get("evaluation_metadata", {}),
        "statistics": data.get("statistics", {}),
        "entries": entries,
        "failed": data.get("statistics", {}).get("failed_evaluations", 0),
    }


def discover_evaluations():
    """Zbiera najnowszy raport ewaluacji dla każdej pary (model, domena)."""
    if not EVAL_BASE_DIR:
        return {}, ["EVAL_BASE_DIR jest pusty — brak ocen sędziego"]

    discovered = {}
    warnings = []

    for model_label, subdir in EVAL_DIRS.items():
        model_dir = os.path.join(EVAL_BASE_DIR, subdir)
        if not os.path.isdir(model_dir):
            warnings.append(f"{model_label}: brak katalogu {model_dir}")
            continue

        by_domain = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "llm_eval_test_*_rag_*.json"))):
            m = re.search(r"llm_eval_test_(.+?)_rag_\d{8}_\d{6}", os.path.basename(path))
            if m and m.group(1) in DOMAINS:
                by_domain[m.group(1)] = path

        for domain in DOMAINS:
            path = by_domain.get(domain)
            if not path:
                warnings.append(f"{model_label} / {domain}: brak raportu ewaluacji")
                continue

            report = load_evaluation_file(path)

            # Zabezpieczenie przed raportem innego modelu wrzuconym do tego katalogu
            source = str(report["metadata"].get("source_file", "")).replace("\\", "/").lower()
            expected = f"{subdir}_new/"
            if source and expected not in source:
                warnings.append(
                    f"{model_label} / {domain}: raport pochodzi z innego modelu "
                    f"({os.path.basename(path)} ← {source}) — POMINIĘTY"
                )
                continue

            if report["failed"]:
                warnings.append(f"{model_label} / {domain}: {report['failed']} ocen nieudanych (pominięte)")

            discovered[(model_label, domain)] = report

    return discovered, warnings


# ─── POMOCNIKI ──────────────────────────────────────────────────────────────

def average_level(report):
    levels = [e["level"] for e in report["entries"]]
    return float(np.mean(levels)) if levels else None


def conflict_rate(report):
    entries = report["entries"]
    if not entries:
        return None
    return 100.0 * sum(1 for e in entries if e["conflict"]) / len(entries)


# ─── GENERATORY WYKRESÓW ────────────────────────────────────────────────────

def plot_7_avg_level(discovered):
    """Wykres 7: Średnia ocena sędziego (1-5) per model × domena."""
    series, all_values = model_series(discovered, average_level)
    if not all_values:
        print("  ⚠ Brak danych do wykresu 7 (średnia ocena)")
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    draw_grouped_bars(ax, [DOMAIN_LABELS.get(d, d) for d in DOMAINS], series, "{:.2f}", 0.04)
    ax.set_title("Ocena jakościowa odpowiedzi — LLM-as-a-Judge\n(skala 1-5, sędzia: gpt-5.4-mini, 100 pytań na zbiór)")
    ax.set_ylabel("Średnia ocena (1-5)")
    ax.set_ylim(1, 5.4)
    ax.axhline(y=4.0, color="#2C3E50", linestyle="--", alpha=0.4, linewidth=1.2)
    ax.text(ax.get_xlim()[1], 4.0, " próg 4.0", va="center", fontsize=9, color="#2C3E50")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_llm_judge_avg_level.png"))
    plt.close()
    print("  ✓ 07_llm_judge_avg_level.png")


def plot_9_factual_conflicts(discovered):
    """Wykres 9: Odsetek odpowiedzi ze sprzecznością faktograficzną (halucynacje)."""
    series, all_values = model_series(discovered, conflict_rate)
    if not all_values:
        print("  ⚠ Brak danych do wykresu 9 (sprzeczności faktograficzne)")
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    draw_grouped_bars(ax, [DOMAIN_LABELS.get(d, d) for d in DOMAINS], series, "{:.0f}%", max(all_values) * 0.03)
    ax.set_title("Odpowiedzi ze sprzecznością faktograficzną wobec kontekstu RAG\n(im mniej, tym lepiej)")
    ax.set_ylabel("Udział odpowiedzi (%)")
    ax.set_ylim(0, max(all_values) * 1.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "09_llm_judge_factual_conflicts.png"))
    plt.close()
    print("  ✓ 09_llm_judge_factual_conflicts.png")


def print_eval_summary(discovered):
    """Wypisuje tabelę zbiorczą ocen jakościowych."""
    print("\n" + "=" * 104)
    print("PODSUMOWANIE EWALUACJI LLM-AS-A-JUDGE")
    print("=" * 104)
    header = (f"{'Model':<13} {'Domena':<11} {'n':<5} {'Śr. ocena':<11} {'≥4':<8} {'≤2':<8} "
              f"{'Konflikty':<11} {'Ocena@hit':<11} {'Ocena@miss':<11}")
    print(header)
    print("-" * 104)

    for model in EVAL_DIRS:
        for domain in DOMAINS:
            report = discovered.get((model, domain))
            if not report:
                continue
            entries = report["entries"]
            total = len(entries)
            levels = np.array([e["level"] for e in entries])
            hits = [e["level"] for e in entries if e["rag_hit"] is True]
            misses = [e["level"] for e in entries if e["rag_hit"] is False]
            print(f"{model:<13} {domain:<11} {total:<5} {levels.mean():<11.3f} "
                  f"{100.0 * (levels >= 4).mean():<8.0f} {100.0 * (levels <= 2).mean():<8.0f} "
                  f"{conflict_rate(report):<11.0f} "
                  f"{(f'{np.mean(hits):.2f}' if hits else '—'):<11} "
                  f"{(f'{np.mean(misses):.2f}' if misses else '—'):<11}")

    print("=" * 104)
    print("≥4 / ≤2 / Konflikty podane w % odpowiedzi. Ocena@hit i Ocena@miss — średnia w podziale na trafienie RAG.")


# ─── MAIN ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("  ANALYTICS-GRAPHS: Wykresy ewaluacji LLM-as-a-Judge")
    print(f"  Źródło: {EVAL_BASE_DIR or '— (ścieżka nieustawiona)'}")
    print("=" * 70)

    print("\n[1/2] Wykrywanie raportów ewaluacji...")
    discovered, warnings = discover_evaluations()

    for (model, domain), report in discovered.items():
        print(f"  ✓ {model:<12} / {domain:<10} {os.path.basename(report['path'])} "
              f"({len(report['entries'])} ocen)")
    for w in warnings:
        print(f"  ⚠ {w}")

    expected = len(EVAL_DIRS) * len(DOMAINS)
    print(f"\nKompletność zestawu: {len(discovered)}/{expected} kombinacji model × domena")

    if not discovered:
        print("❗️ Brak raportów ewaluacji — uruchom analytics/TestDatasetOpenAi/run_batch_evaluation.py")
        return

    if len(discovered) < expected:
        print("⚠ Zestaw niekompletny — brakujące kombinacje nie pojawią się na wykresach.")

    print(f"\n[2/2] Generowanie wykresów do: {OUTPUT_DIR}")
    plot_7_avg_level(discovered)
    plot_9_factual_conflicts(discovered)

    print_eval_summary(discovered)

    print(f"\n✅ Wykresy zapisane w: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
