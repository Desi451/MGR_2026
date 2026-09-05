# -*- coding: utf-8 -*-
"""
Wizualizacja wyników ewaluacji LLM-as-a-Judge (analytics/evaluation_results).
Komplet: 3 modele (Bielik-11B, PLLuM-8B, EuroLLM-9B) × 3 domeny (uokik, rynek, opieka_v2).

Źródła:
  4, 5 — test_{domena}_rag_*.json z model_training/{model}/test_results
  7, 9 — llm_eval_*.json produkowane przez analytics/TestDatasetOpenAi/evaluate_with_scale_openai.py

Wykresy:
  4. Trafność wyszukiwania kontekstu RAG (Precision@k)
  5. Średnie podobieństwo semantyczne odpowiedzi
  7. Średnia ocena jakościowa (skala 1-5) per model × domena
  9. Odsetek odpowiedzi ze sprzecznością faktograficzną

Wszystkie cztery wykresy opisują ten sam zestaw wag. Pilnuje tego dopasowanie po polu
`evaluation_metadata.source_file`: raport sędziego trafia na wykres tylko wtedy, gdy ocenia
dokładnie ten plik testowy, który wykryto w test_results. Raporty starszych generacji
(v7 w evaluation_results/archive/v2) są przez to pomijane — wskazują na testy, których
w test_results już nie ma. Bez tego wykresy 7 i 9 pokazywałyby inne modele, inne pytania
i inną jakość wyszukiwania niż wykresy 4 i 5.

Skrypt jest samodzielny. Z generate_graphs.py bierze wyłącznie ścieżkę wyjściową i listę domen —
wykresy słupkowe mają inną budowę niż tamtejsze krzywe strat, więc pomocniki są tutejsze.
"""

import json
import os
import re
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_graphs import OUTPUT_DIR, DOMAINS, MODELS

# ─── KONFIGURACJA ───────────────────────────────────────────────────────────

# Katalog z test_results/{model}. Puste = brak testów, wykresy 4 i 5 pomijane.
TEST_BASE_DIR = "d:/MGR_2026/model_training"

# Drzewo raportów sędziego, przeszukiwane rekurencyjnie. O przypisaniu raportu do pary
# model × domena decyduje jego source_file, a nie położenie pliku.
EVAL_ROOT_DIR = "d:/MGR_2026/analytics/TestDatasetOpenAi/results"

# Raport kanoniczny nazywa się llm_eval_{test}_{sędzia}.json. Warianty promptu sędziego
# (eksperymenty A/B) mają dodatkowy przyrostek — używane tylko w razie braku kanonicznego,
# w kolejności z tej listy.
JUDGE_VARIANT_FALLBACK = ["A_pelna", "A2_pelna_powtorka"]

DOMAIN_LABELS = {
    "uokik": "UOKiK",
    "rynek": "RYNEK",
    "opieka": "OPIEKA",
    "opieka_v2": "OPIEKA v2",
}

MODEL_COLORS = {
    "Bielik-11B": "#E74C3C",
    "PLLuM-8B": "#3498DB",
    "EuroLLM-9B": "#2ECC71",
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


def judge_variant(filename):
    """Przyrostek wariantu promptu sędziego; '' dla raportu kanonicznego, None dla obcej nazwy."""
    m = re.match(r"llm_eval_(test_.+?_rag_\d{8}_\d{6})_(.+)\.json$", filename)
    if not m:
        return None
    judge_and_variant = m.group(2)
    parts = judge_and_variant.split("_", 1)
    return parts[1] if len(parts) > 1 else ""


def discover_evaluations(tests):
    """
    Zbiera raporty sędziego dla wykrytych testów RAG.

    Dopasowanie idzie po `source_file` raportu, nie po jego położeniu — raport liczy się
    tylko wtedy, gdy ocenia ten sam plik testowy, który stoi za wykresami 4 i 5.
    """
    if not EVAL_ROOT_DIR or not tests:
        return {}, ["brak testów RAG albo EVAL_ROOT_DIR jest pusty — pomijam oceny sędziego"]

    wanted = {os.path.basename(t["path"]).lower(): key for key, t in tests.items()}
    candidates = {}

    for path in sorted(glob.glob(os.path.join(EVAL_ROOT_DIR, "**", "llm_eval_*.json"),
                                 recursive=True)):
        variant = judge_variant(os.path.basename(path))
        if variant is None:
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                source = json.load(f).get("evaluation_metadata", {}).get("source_file", "")
        except (ValueError, OSError):
            continue
        key = wanted.get(os.path.basename(str(source).replace("\\", "/")).lower())
        if key:
            candidates.setdefault(key, []).append((variant, path))

    discovered = {}
    warnings = []

    for model_label, model_dir in MODELS.items():
        for domain in DOMAINS:
            key = (model_label, domain)
            if key not in tests:
                continue

            found = dict(candidates.get(key, []))
            variant = next((v for v in [""] + JUDGE_VARIANT_FALLBACK if v in found), None)
            if variant is None:
                warnings.append(f"{model_label} / {domain}: brak oceny sędziego dla "
                                f"{os.path.basename(tests[key]['path'])}")
                continue
            if variant:
                warnings.append(f"{model_label} / {domain}: brak raportu kanonicznego, "
                                f"użyto wariantu '{variant}'")

            report = load_evaluation_file(found[variant])
            if report["failed"]:
                warnings.append(f"{model_label} / {domain}: {report['failed']} ocen nieudanych (pominięte)")

            discovered[key] = report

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


def parse_test_file(filepath):
    """Wczytuje raport testu RAG — metryki retrievera leżą w metadanych."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    metadata = data.get("metadata", {})
    tested = str(metadata.get("model_tested", "")).replace("\\", "/").rstrip("/")
    return {
        "path": filepath,
        "metadata": metadata,
        "results": data.get("results", []),
        "run_tag": os.path.basename(tested),
    }


def discover_tests():
    """Zbiera najnowszy test RAG dla każdej pary (model, domena)."""
    if not TEST_BASE_DIR:
        return {}, ["TEST_BASE_DIR jest pusty — brak testów RAG"]

    discovered = {}
    warnings = []

    for model_label, model_dir in MODELS.items():
        for domain in DOMAINS:
            pattern = os.path.join(TEST_BASE_DIR, model_dir, "test_results",
                                   f"test_{domain}_rag_*.json")
            # Nazwa pliku kończy się znacznikiem czasu, więc sortowanie = chronologia
            matches = sorted(glob.glob(pattern))
            if not matches:
                warnings.append(f"{model_label} / {domain}: brak testu RAG")
                continue
            discovered[(model_label, domain)] = parse_test_file(matches[-1])

    return discovered, warnings


def model_series(discovered, value_fn):
    """Buduje serie (model, kolor, wartości per domena) dla wykresów pogrupowanych."""
    series = []
    all_values = []
    for model in MODELS:
        values = []
        for domain in DOMAINS:
            entry = discovered.get((model, domain))
            values.append(value_fn(entry) if entry else None)
        all_values += [v for v in values if v is not None]
        series.append((model, MODEL_COLORS.get(model, "#999"), values))
    return series, all_values


def draw_grouped_bars(ax, group_labels, series, value_fmt, label_offset):
    """
    Rysuje pogrupowane słupki.
    series: lista (nazwa_serii, kolor, wartości[len(group_labels)] z None dla braków).
    """
    n_series = len(series)
    x = np.arange(len(group_labels))
    width = 0.8 / n_series

    for i, (name, color, values) in enumerate(series):
        offset = (i - (n_series - 1) / 2) * width
        plotted_x = [x[j] + offset for j, v in enumerate(values) if v is not None]
        plotted_v = [v for v in values if v is not None]
        if not plotted_v:
            continue
        bars = ax.bar(plotted_x, plotted_v, width=width * 0.9, color=color,
                      edgecolor="white", linewidth=1.2, label=name)
        for bar, val in zip(bars, plotted_v):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + label_offset,
                    value_fmt.format(val), ha="center", va="bottom",
                    fontweight="bold", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)


# ─── GENERATORY WYKRESÓW ────────────────────────────────────────────────────

def retrieval_setup_label(tests):
    """Buduje opis konfiguracji retrievera na podstawie metadanych testów."""
    top_ks = {t["metadata"].get("top_k_retriever") for t in tests.values()}
    faiss_ks = {t["metadata"].get("faiss_top_k") for t in tests.values()}
    rerankers = {bool(t["metadata"].get("use_reranker")) for t in tests.values()}

    top_k = top_ks.pop() if len(top_ks) == 1 else "k"
    metric = f"Precision@{top_k}"
    if rerankers == {True} and len(faiss_ks) == 1:
        return metric, f"reranking do {top_k} chunka z FAISS top-{faiss_ks.pop()}"
    return metric, "bez rerankingu"


def plot_4_rag_precision(tests):
    """
    Wykres 4: RAG Precision@k — jeden słupek na domenę.

    Wyszukiwanie nie zależy od modelu generującego: przy wspólnym indeksie, wspólnym ziarnie
    i tym samym zestawie pytań wszystkie modele dostają identyczne fragmenty. Rozbicie na modele
    dawałoby trzy równe słupki i sugerowało porównanie, którego tu nie ma — wykres opisuje
    korpus i retriever, nie model.
    """
    values, labels = [], []
    for domain in DOMAINS:
        per_model = {t["metadata"].get("rag_precision_at_k")
                     for (_, d), t in tests.items()
                     if d == domain and t["metadata"].get("rag_precision_at_k") is not None}
        if not per_model:
            continue
        if len(per_model) > 1:
            print(f"  ⚠ {domain}: modele różnią się precyzją retrievera {sorted(per_model)} — "
                  f"to sygnał niespójnej konfiguracji testów, na wykresie średnia")
        values.append(sum(per_model) / len(per_model))
        labels.append(DOMAIN_LABELS.get(domain, domain))

    if not values:
        print("  ⚠ Brak danych do wykresu 4 (RAG precision)")
        return

    metric, setup = retrieval_setup_label(tests)
    counts = {t["metadata"].get("num_questions") for t in tests.values()}
    sample = f"{counts.pop()} pytań testowych na zbiór" if len(counts) == 1 else "różna liczba pytań na zbiór"

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(labels, values, width=0.5, color="#5D6D7E", edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{val:.2f}",
                ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_title(f"Trafność wyszukiwania kontekstu RAG ({metric})\n{setup} — {sample}")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0.9, color="#2C3E50", linestyle="--", alpha=0.4, linewidth=1.2)
    ax.text(ax.get_xlim()[1], 0.9, " próg 0.90", va="center", fontsize=9, color="#2C3E50")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_rag_precision.png"))
    plt.close()
    print("  ✓ 04_rag_precision.png")


def plot_5_avg_similarity(tests):
    """Wykres 5: Avg Similarity Score per model × domena."""
    series, all_values = model_series(tests, lambda t: t["metadata"].get("avg_similarity_score"))
    if not all_values:
        print("  ⚠ Brak danych do wykresu 5 (avg similarity)")
        return

    # Oś przycięta do zakresu danych (różnice są rzędu 0.01, pełne 0–1 byłoby nieczytelne)
    lower = max(0.0, np.floor((min(all_values) - 0.01) * 100) / 100)
    upper = min(1.0, np.ceil((max(all_values) + 0.005) * 100) / 100)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    draw_grouped_bars(ax, [DOMAIN_LABELS.get(d, d) for d in DOMAINS], series, "{:.4f}", (upper - lower) * 0.02)
    ax.set_title("Średnie podobieństwo semantyczne odpowiedzi\n(Cosine Similarity — multilingual-e5-large)")
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(lower, upper)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_avg_similarity.png"))
    plt.close()
    print("  ✓ 05_avg_similarity.png")


def print_test_summary(tests):
    """Tabela zbiorcza testów RAG — checkpoint, trafność retrievera, podobieństwo, odmowy."""
    print("\n" + "=" * 96)
    print("PODSUMOWANIE TESTÓW RAG (zwycięzcy siatki ablacji)")
    print("=" * 96)
    print(f"{'Model':<13} {'Domena':<11} {'Checkpoint':<24} {'n':<5} "
          f"{'Precision':<11} {'Similarity':<12} {'Odmowy':<8}")
    print("-" * 96)

    for model in MODELS:
        for domain in DOMAINS:
            test = tests.get((model, domain))
            if not test:
                continue
            meta = test["metadata"]
            print(f"{model:<13} {domain:<11} {test['run_tag']:<24} {meta.get('num_questions', 0):<5} "
                  f"{meta.get('rag_precision_at_k', 0):<11.2f} "
                  f"{meta.get('avg_similarity_score', 0):<12.4f} "
                  f"{meta.get('refusal_rate', 0):<8.2f}")

    print("=" * 96)
    print("Precision liczona dla retrievera wspólnego dla wszystkich modeli, stąd równe wartości w domenie.")


def plot_7_avg_level(discovered):
    """Wykres 7: Średnia ocena sędziego (1-5) per model × domena."""
    series, all_values = model_series(discovered, average_level)
    if not all_values:
        print("  ⚠ Brak danych do wykresu 7 (średnia ocena)")
        return

    counts = {len(r["entries"]) for r in discovered.values()}
    sample = f"{counts.pop()} pytań na zbiór" if len(counts) == 1 else "różna liczba pytań na zbiór"

    fig, ax = plt.subplots(figsize=(10, 5.5))
    draw_grouped_bars(ax, [DOMAIN_LABELS.get(d, d) for d in DOMAINS], series, "{:.2f}", 0.04)
    ax.set_title(f"Ocena jakościowa odpowiedzi — LLM-as-a-Judge\n(skala 1-5, sędzia: gpt-5.4-mini, {sample})")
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

    for model in MODELS:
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
    print(f"  Testy RAG: {TEST_BASE_DIR or '— (ścieżka nieustawiona)'}")
    print(f"  Oceny:     {EVAL_ROOT_DIR or '— (ścieżka nieustawiona)'}")
    print("=" * 70)

    expected = len(MODELS) * len(DOMAINS)

    print("\n[1/3] Wykrywanie testów RAG...")
    tests, test_warnings = discover_tests()
    for (model, domain), test in tests.items():
        print(f"  ✓ {model:<12} / {domain:<10} {os.path.basename(test['path'])} "
              f"[{test['run_tag']}]")
    for w in test_warnings:
        print(f"  ⚠ {w}")
    print(f"  → {len(tests)}/{expected} kombinacji model × domena")

    print("\n[2/3] Wykrywanie raportów ewaluacji (dopasowanie po source_file)...")
    discovered, warnings = discover_evaluations(tests)
    for (model, domain), report in discovered.items():
        print(f"  ✓ {model:<12} / {domain:<10} {os.path.basename(report['path'])} "
              f"({len(report['entries'])} ocen)")
    for w in warnings:
        print(f"  ⚠ {w}")
    print(f"  → {len(discovered)}/{expected} kombinacji model × domena")

    if not tests and not discovered:
        print("❗️ Brak danych — uruchom testy RAG lub analytics/TestDatasetOpenAi/run_batch_evaluation.py")
        return

    print(f"\n[3/3] Generowanie wykresów do: {OUTPUT_DIR}")
    plot_4_rag_precision(tests)
    plot_5_avg_similarity(tests)
    plot_7_avg_level(discovered)
    plot_9_factual_conflicts(discovered)

    if tests:
        print_test_summary(tests)
    if discovered:
        print_eval_summary(discovered)

    print(f"\n✅ Wykresy zapisane w: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
