# -*- coding: utf-8 -*-
"""
Wizualizacja wyników ewaluacji LLM-as-a-Judge (analytics/evaluation_results).
Komplet: 3 modele (Bielik-11B, PLLuM-8B, EuroLLM-9B) × 3 domeny (uokik, rynek, opieka_v2).

Źródło: llm_eval_test_{domena}_rag_*.json produkowane przez
analytics/TestDatasetOpenAi/evaluate_with_scale_openai.py.

Wykresy:
   7. Średnia ocena jakościowa (skala 1-5) per model × domena
   8. Rozkład poziomów ocen 1-5 (udziały procentowe)
   9. Odsetek odpowiedzi ze sprzecznością faktograficzną
  10. Zależność Cosine Similarity od oceny sędziego (czy tania metryka zastępuje LLM-judge)
  11. Wpływ trafienia kontekstu RAG na ocenę jakościową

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
    MODEL_COLORS,
    draw_grouped_bars,
    make_grid,
)

# ─── KONFIGURACJA ───────────────────────────────────────────────────────────

EVAL_BASE_DIR = "d:/MGR_2026/analytics/evaluation_results"

# Etykieta modelu → podkatalog w evaluation_results
EVAL_DIRS = {
    "Bielik-11B": "bielik",
    "PLLuM-8B": "pllum",
    "EuroLLM-9B": "eurollm",
}

LEVELS = [5, 4, 3, 2, 1]

LEVEL_COLORS = {
    5: "#27AE60",
    4: "#A3CB38",
    3: "#F1C40F",
    2: "#E67E22",
    1: "#C0392B",
}

LEVEL_LABELS = {
    5: "5 — doskonała",
    4: "4 — bardzo dobra",
    3: "3 — dobra",
    2: "2 — dostateczna",
    1: "1 — słaba",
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


def rank_with_ties(values):
    """Rangi z uśrednianiem remisów — podstawa korelacji Spearmana bez scipy."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1)

    sorted_values = np.asarray(values)[order]
    start = 0
    for i in range(1, len(sorted_values) + 1):
        if i == len(sorted_values) or sorted_values[i] != sorted_values[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(rank_with_ties(np.asarray(x)), rank_with_ties(np.asarray(y)))[0, 1])


def model_series(discovered, value_fn):
    """Buduje serie (model, kolor, wartości per domena) dla wykresów pogrupowanych."""
    series = []
    all_values = []
    for model in EVAL_DIRS:
        values = []
        for domain in DOMAINS:
            report = discovered.get((model, domain))
            values.append(value_fn(report) if report else None)
        all_values += [v for v in values if v is not None]
        series.append((model, MODEL_COLORS.get(model, "#999"), values))
    return series, all_values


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


def plot_8_level_distribution(discovered):
    """Wykres 8: Rozkład poziomów ocen 1-5 jako udziały procentowe."""
    keys = [(m, d) for m in EVAL_DIRS for d in DOMAINS if (m, d) in discovered]
    if not keys:
        print("  ⚠ Brak danych do wykresu 8 (rozkład ocen)")
        return

    labels = [f"{m}\n{DOMAIN_LABELS.get(d, d)}" for m, d in keys]
    y = np.arange(len(keys))

    shares = {level: [] for level in LEVELS}
    for key in keys:
        entries = discovered[key]["entries"]
        total = len(entries)
        for level in LEVELS:
            count = sum(1 for e in entries if e["level"] == level)
            shares[level].append(100.0 * count / total if total else 0.0)

    fig, ax = plt.subplots(figsize=(12, 0.75 * len(keys) + 3))
    left = np.zeros(len(keys))
    for level in LEVELS:
        values = np.array(shares[level])
        ax.barh(y, values, left=left, color=LEVEL_COLORS[level], edgecolor="white",
                linewidth=1.0, label=LEVEL_LABELS[level], height=0.65)
        for yi, (val, base) in enumerate(zip(values, left)):
            if val >= 4:
                ax.text(base + val / 2, yi, f"{val:.0f}%", ha="center", va="center",
                        fontsize=9, fontweight="bold", color="white")
        left += values

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Udział odpowiedzi (%)")
    ax.set_title("Rozkład ocen jakościowych odpowiedzi w skali 1-5")
    ax.legend(fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "08_llm_judge_level_distribution.png"))
    plt.close()
    print("  ✓ 08_llm_judge_level_distribution.png")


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


def plot_10_similarity_vs_level(discovered):
    """Wykres 10: Czy Cosine Similarity przewiduje ocenę sędziego."""
    pooled_levels = []
    pooled_sims = []
    for report in discovered.values():
        for e in report["entries"]:
            if e["similarity"] is not None:
                pooled_levels.append(e["level"])
                pooled_sims.append(e["similarity"])

    if not pooled_levels:
        print("  ⚠ Brak danych do wykresu 10 (similarity vs ocena)")
        return

    pooled_levels = np.array(pooled_levels)
    pooled_sims = np.array(pooled_sims)
    rho = spearman(pooled_sims, pooled_levels)

    fig, axes = make_grid(1, 2, 7.0, 5.0)

    # Panel lewy: średnia similarity w każdej klasie oceny
    ax = axes[0][0]
    levels_present = [lv for lv in sorted(set(pooled_levels))]
    means = [pooled_sims[pooled_levels == lv].mean() for lv in levels_present]
    counts = [int((pooled_levels == lv).sum()) for lv in levels_present]
    stds = [pooled_sims[pooled_levels == lv].std() for lv in levels_present]

    bars = ax.bar([str(lv) for lv in levels_present], means,
                  yerr=stds, capsize=4, width=0.55,
                  color=[LEVEL_COLORS[lv] for lv in levels_present],
                  edgecolor="white", linewidth=1.2)
    for bar, mean, count in zip(bars, means, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                f"{mean:.3f}\nn={count}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("Średnie podobieństwo w klasach oceny", fontsize=12)
    ax.set_xlabel("Ocena sędziego (1-5)")
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(max(0.0, min(means) - 0.06), 1.0)
    ax.grid(axis="y", alpha=0.3)

    # Panel prawy: siła zależności w poszczególnych zbiorach
    ax2 = axes[0][1]
    keys = [(m, d) for m in EVAL_DIRS for d in DOMAINS if (m, d) in discovered]
    rhos = []
    for key in keys:
        entries = [e for e in discovered[key]["entries"] if e["similarity"] is not None]
        rhos.append(spearman([e["similarity"] for e in entries], [e["level"] for e in entries]))

    y = np.arange(len(keys))
    ax2.barh(y, rhos, color=[MODEL_COLORS.get(k[0], "#999") for k in keys],
             edgecolor="white", linewidth=1.2, height=0.6)
    for yi, val in enumerate(rhos):
        ax2.text(val + 0.01, yi, f"{val:.2f}", va="center", fontsize=9, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{m} — {DOMAIN_LABELS.get(d, d)}" for m, d in keys], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(1.0, max(rhos) * 1.2) if rhos else 1.0)
    ax2.set_xlabel("Korelacja Spearmana (similarity ↔ ocena)")
    ax2.set_title("Siła zależności w poszczególnych zbiorach", fontsize=12)
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Czy podobieństwo kosinusowe zastępuje ocenę jakościową?  (ρ łącznie = {rho:.2f})",
                 fontsize=15, fontweight="bold", y=1.01)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "10_similarity_vs_judge_level.png"))
    plt.close()
    print(f"  ✓ 10_similarity_vs_judge_level.png  (ρ = {rho:.3f})")


def plot_11_rag_hit_impact(discovered):
    """Wykres 11: Średnia ocena przy trafionym vs nietrafionym kontekście RAG."""
    keys = [(m, d) for m in EVAL_DIRS for d in DOMAINS if (m, d) in discovered]
    if not keys:
        print("  ⚠ Brak danych do wykresu 11 (wpływ trafienia RAG)")
        return

    hit_values = []
    miss_values = []
    hit_counts = []
    miss_counts = []
    for key in keys:
        entries = discovered[key]["entries"]
        hits = [e["level"] for e in entries if e["rag_hit"] is True]
        misses = [e["level"] for e in entries if e["rag_hit"] is False]
        hit_values.append(float(np.mean(hits)) if hits else None)
        miss_values.append(float(np.mean(misses)) if misses else None)
        hit_counts.append(len(hits))
        miss_counts.append(len(misses))

    labels = [f"{m}\n{DOMAIN_LABELS.get(d, d)}" for m, d in keys]
    series = [
        (f"Kontekst trafiony (n={sum(hit_counts)})", "#27AE60", hit_values),
        (f"Kontekst nietrafiony (n={sum(miss_counts)})", "#C0392B", miss_values),
    ]

    fig, ax = plt.subplots(figsize=(max(10, 1.4 * len(keys)), 5.5))
    draw_grouped_bars(ax, labels, series, "{:.2f}", 0.04)
    ax.set_title("Wpływ trafienia kontekstu RAG na ocenę jakościową\n(brak spadku przy nietrafieniu = model bezpiecznie odmawia zamiast halucynować)")
    ax.set_ylabel("Średnia ocena (1-5)")
    ax.set_ylim(1, 5.4)
    ax.tick_params(axis="x", labelsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "11_rag_hit_impact_on_level.png"))
    plt.close()
    print("  ✓ 11_rag_hit_impact_on_level.png")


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
    print(f"  Źródło: {EVAL_BASE_DIR}")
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
    plot_8_level_distribution(discovered)
    plot_9_factual_conflicts(discovered)
    plot_10_similarity_vs_level(discovered)
    plot_11_rag_hit_impact(discovered)

    print_eval_summary(discovered)

    print(f"\n✅ Wykresy zapisane w: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
