# -*- coding: utf-8 -*-
"""
Skrypt analityczny do wizualizacji wyników treningów i testów RAG.
Generuje wykresy porównawcze dla modeli: Bielik-11B, PLLuM-8B, EuroLLM-9B.

Wykresy:
  1. Krzywe strat (train vs eval) per model × domena
  2. Porównanie końcowego eval loss między modelami (domena uokik)
  3. Porównanie końcowego eval loss między domenami (model PLLuM)
  4. RAG Precision@5 per model × domena
  5. Avg Similarity Score per model × domena
  6. Rozkład similarity_score (histogram + box plot)
  7. Scatter: similarity_score vs rag_best_match_rank
"""

import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# ─── KONFIGURACJA ŚCIEŻEK ───────────────────────────────────────────────────

BASE_DIR = "d:/MGR_2026/model_training"
OUTPUT_DIR = "d:/MGR_2026/analytics-graphs/output"

# Pliki treningowe (tylko v5 + Bielik v4 jako jedyny z testem)
TRAINING_FILES = {
    # (model_label, domena, wersja): ścieżka
    ("Bielik-11B", "uokik", "v4"): os.path.join(BASE_DIR, "bielik_new/training_results/training_results_uokik_Bielik-11B-v3.0-Instruct_20260530_182443.txt"),
    ("Bielik-11B", "uokik", "v5"): os.path.join(BASE_DIR, "bielik_new/training_results/training_results_uokik_Bielik-11B-v3.0-Instruct_20260608_012138.txt"),
    ("PLLuM-8B", "uokik", "v4"): os.path.join(BASE_DIR, "pllum_new/training_results/training_results_Llama-PLLuM-8B-instruct_20260530_134914.txt"),
    ("PLLuM-8B", "uokik", "v5"): os.path.join(BASE_DIR, "pllum_new/training_results/training_results_Llama-PLLuM-8B-instruct_20260606_195845.txt"),
    ("PLLuM-8B", "rynek", "v5"): os.path.join(BASE_DIR, "pllum_new/training_results/training_results_Llama-PLLuM-8B-instruct_20260607_030705.txt"),
    ("PLLuM-8B", "opieka", "v5"): os.path.join(BASE_DIR, "pllum_new/training_results/training_results_Llama-PLLuM-8B-instruct_20260612_213000.txt"),
    ("EuroLLM-9B", "uokik", "v5"): os.path.join(BASE_DIR, "eurollm_new/training_results/training_results_uokik_EuroLLM-9B-Instruct_20260609_003514.txt"),
    ("EuroLLM-9B", "rynek", "v5"): os.path.join(BASE_DIR, "eurollm_new/training_results/training_results_rynek_EuroLLM-9B-Instruct_20260610_035453.txt"),
}

# Pliki testowe
TEST_FILES = {
    ("Bielik-11B", "uokik", "v4"): os.path.join(BASE_DIR, "bielik_new/test_results/test_uokik_rag_20260531_155547.json"),
    ("PLLuM-8B", "uokik", "v5"): os.path.join(BASE_DIR, "pllum_new/test_results/test_uokik_rag_20260606_204429.json"),
    ("PLLuM-8B", "rynek", "v5"): os.path.join(BASE_DIR, "pllum_new/test_results/test_rynek_rag_20260607_123523.json"),
    ("PLLuM-8B", "opieka", "v5"): os.path.join(BASE_DIR, "pllum_new/test_results/test_opieka_rag_20260612_222049.json"),
}

# ─── KOLORY I STYL ──────────────────────────────────────────────────────────

MODEL_COLORS = {
    "Bielik-11B": "#E74C3C",
    "PLLuM-8B": "#3498DB",
    "EuroLLM-9B": "#2ECC71",
}

DOMAIN_COLORS = {
    "uokik": "#9B59B6",
    "rynek": "#E67E22",
    "opieka": "#1ABC9C",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


# ─── PARSERY ────────────────────────────────────────────────────────────────

def parse_training_file(filepath):
    """Parsuje plik wynikowy treningu .txt i zwraca słownik z metrykami."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    result = {
        "final_train_loss": None,
        "training_duration_s": None,
        "intervals": [],  # lista {pct, step, train_loss, eval_loss}
        "lora_r": None,
        "lora_alpha": None,
        "lr": None,
        "max_seq_len": None,
        "epochs": None,
    }

    # Końcowa strata treningowa
    m = re.search(r"Końcowa strata treningowa:\s*([\d.]+)", content)
    if m:
        result["final_train_loss"] = float(m.group(1))

    # Czas treningu
    m = re.search(r"Czas trwania treningu:\s*([\d.]+)\s*sekund", content)
    if m:
        result["training_duration_s"] = float(m.group(1))

    # Interwały strat
    pattern = re.compile(
        r"(\d+)%\s*\(Krok\s*(\d+)\):\s*Strata treningowa\s*=\s*([\d.]+)"
        r"(?:,\s*Strata walidacyjna\s*=\s*([\d.]+|N/A))?"
    )
    for m in pattern.finditer(content):
        pct = int(m.group(1))
        step = int(m.group(2))
        train_loss = float(m.group(3))
        eval_str = m.group(4)
        eval_loss = float(eval_str) if eval_str and eval_str != "N/A" else None
        result["intervals"].append({
            "pct": pct,
            "step": step,
            "train_loss": train_loss,
            "eval_loss": eval_loss,
        })

    # Hiperparametry
    m = re.search(r"Ranga LoRA \(r\):\s*(\d+)", content)
    if m:
        result["lora_r"] = int(m.group(1))

    m = re.search(r"Alpha LoRA:\s*(\d+)", content)
    if m:
        result["lora_alpha"] = int(m.group(1))

    m = re.search(r"Współczynnik uczenia:\s*([\d.e\-]+)", content)
    if m:
        result["lr"] = m.group(1)

    m = re.search(r"Maksymalna długość sekwencji:\s*(\d+)", content)
    if m:
        result["max_seq_len"] = int(m.group(1))

    m = re.search(r"Liczba epok:\s*(\d+)", content)
    if m:
        result["epochs"] = int(m.group(1))

    return result


def parse_test_file(filepath):
    """Parsuje plik testowy .json i zwraca metadata + listę wyników."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    metadata = data.get("metadata", {})
    results = data.get("results", [])

    similarity_scores = [r["similarity_score"] for r in results if "similarity_score" in r]
    rag_ranks = []
    for r in results:
        rank = r.get("rag_best_match_rank")
        sim = r.get("similarity_score")
        if rank is not None and sim is not None:
            rag_ranks.append((rank, sim))

    return {
        "metadata": metadata,
        "results": results,
        "similarity_scores": similarity_scores,
        "rag_rank_sim_pairs": rag_ranks,
    }


# ─── GENERATORY WYKRESÓW ────────────────────────────────────────────────────

def plot_1_loss_curves(training_data):
    """Wykres 1: Krzywe train/eval loss per model × domena (subploty)."""
    # Filtruj tylko v5 (+ Bielik v4 z testem)
    keys_v5 = [(k, v) for k, v in training_data.items() if k[2] == "v5"]

    n = len(keys_v5)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows), squeeze=False)
    fig.suptitle("Przebieg funkcji strat w procesie dostrajania QLoRA", fontsize=15, fontweight="bold", y=1.02)

    for idx, (key, data) in enumerate(keys_v5):
        model, domain, version = key
        ax = axes[idx // cols][idx % cols]
        intervals = data["intervals"]
        pcts = [iv["pct"] for iv in intervals]
        train_losses = [iv["train_loss"] for iv in intervals]
        eval_losses = [iv["eval_loss"] for iv in intervals]

        color = MODEL_COLORS.get(model, "#333")
        ax.plot(pcts, train_losses, "o-", color=color, label="Train Loss", linewidth=2, markersize=5)

        eval_pcts = [p for p, e in zip(pcts, eval_losses) if e is not None]
        eval_vals = [e for e in eval_losses if e is not None]
        if eval_vals:
            ax.plot(eval_pcts, eval_vals, "s--", color=color, alpha=0.7, label="Eval Loss", linewidth=2, markersize=5)

        ax.set_title(f"{model} — domena {domain.upper()}", fontsize=11)
        ax.set_xlabel("Postęp treningu (%)")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 105)

    # Ukryj puste subploty
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_loss_curves_v5.png"))
    plt.close()
    print("  ✓ 01_loss_curves_v5.png")


def plot_2_cross_model_eval_loss(training_data):
    """Wykres 2: Porównanie końcowego eval loss między modelami (domena uokik, v5)."""
    models_uokik_v5 = {}
    for (model, domain, version), data in training_data.items():
        if domain == "uokik" and version == "v5":
            # Znajdź ostatni eval loss (nie-None)
            eval_losses = [iv["eval_loss"] for iv in data["intervals"] if iv["eval_loss"] is not None]
            if eval_losses:
                models_uokik_v5[model] = eval_losses[-1]

    if not models_uokik_v5:
        print("  ⚠ Brak danych do wykresu 2 (cross-model eval loss)")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(models_uokik_v5.keys())
    values = list(models_uokik_v5.values())
    colors = [MODEL_COLORS.get(n, "#999") for n in names]

    bars = ax.bar(names, values, color=colors, width=0.5, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_title("Końcowa wartość funkcji straty walidacyjnej\nporównanie modeli — domena UOKIK")
    ax.set_ylabel("Validation Loss")
    ax.set_ylim(0, max(values) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_cross_model_eval_loss_uokik.png"))
    plt.close()
    print("  ✓ 02_cross_model_eval_loss_uokik.png")


def plot_3_cross_domain_eval_loss(training_data):
    """Wykres 3: Porównanie końcowego eval loss między domenami (model PLLuM v5)."""
    domains_pllum_v5 = {}
    for (model, domain, version), data in training_data.items():
        if model == "PLLuM-8B" and version == "v5":
            eval_losses = [iv["eval_loss"] for iv in data["intervals"] if iv["eval_loss"] is not None]
            if eval_losses:
                domains_pllum_v5[domain] = eval_losses[-1]

    if not domains_pllum_v5:
        print("  ⚠ Brak danych do wykresu 3 (cross-domain eval loss)")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(domains_pllum_v5.keys())
    values = list(domains_pllum_v5.values())
    colors = [DOMAIN_COLORS.get(n, "#999") for n in names]

    bars = ax.bar([n.upper() for n in names], values, color=colors, width=0.5, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_title("Końcowa wartość funkcji straty walidacyjnej\nPLLuM-8B — porównanie domen")
    ax.set_ylabel("Validation Loss")
    ax.set_ylim(0, max(values) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_cross_domain_eval_loss_pllum.png"))
    plt.close()
    print("  ✓ 03_cross_domain_eval_loss_pllum.png")


def plot_4_rag_precision(test_data):
    """Wykres 4: RAG Precision@k per model × domena."""
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = []
    values = []
    colors = []
    for (model, domain, version), data in test_data.items():
        prec = data["metadata"].get("rag_precision_at_k", 0)
        top_k = data["metadata"].get("top_k_retriever", "?")
        label = f"{model}\n{domain.upper()} ({version})"
        labels.append(label)
        values.append(prec)
        colors.append(MODEL_COLORS.get(model, "#999"))

    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=12)

    ax.set_title("Trafność wyszukiwania kontekstu RAG (Precision@5)\nna zbiorze 100 pytań testowych")
    ax.set_ylabel("Precision@5")
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.9, color="#E74C3C", linestyle="--", alpha=0.4, label="Próg 0.90")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_rag_precision.png"))
    plt.close()
    print("  ✓ 04_rag_precision.png")


def plot_5_avg_similarity(test_data):
    """Wykres 5: Avg Similarity Score per model × domena."""
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = []
    values = []
    colors = []
    for (model, domain, version), data in test_data.items():
        sim = data["metadata"].get("avg_similarity_score", 0)
        label = f"{model}\n{domain.upper()} ({version})"
        labels.append(label)
        values.append(sim)
        colors.append(MODEL_COLORS.get(model, "#999"))

    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_title("Średnie podobieństwo semantyczne odpowiedzi\n(Cosine Similarity — multilingual-e5-large)")
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(0.90, 1.0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_avg_similarity.png"))
    plt.close()
    print("  ✓ 05_avg_similarity.png")


def plot_6_similarity_distribution(test_data):
    """Wykres 6: Rozkład similarity_score — osobny histogram per dataset."""
    n = len(test_data)
    cols = min(2, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4.5 * rows), squeeze=False)
    fig.suptitle("Rozkład podobieństwa semantycznego odpowiedzi\n(n=100 pytań testowych per zbiór)",
                 fontsize=14, fontweight="bold", y=1.02)

    for idx, ((model, domain, version), data) in enumerate(test_data.items()):
        ax = axes[idx // cols][idx % cols]
        scores = data["similarity_scores"]
        color = MODEL_COLORS.get(model, "#999")
        label = f"{model} — {domain.upper()} ({version})"

        ax.hist(scores, bins=20, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(x=np.mean(scores), color="#2C3E50", linestyle="--", linewidth=1.5,
                   label=f"Średnia: {np.mean(scores):.4f}")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Cosine Similarity")
        ax.set_ylabel("Liczba pytań")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlim(0.7, 1.02)

    # Ukryj puste subploty
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "06_similarity_distribution.png"))
    plt.close()
    print("  ✓ 06_similarity_distribution.png")

    # --- Box Plot (zakomentowany na życzenie użytkownika) ---
    # fig_bp, ax_bp = plt.subplots(figsize=(9, 5))
    # all_scores = [data["similarity_scores"] for data in test_data.values()]
    # all_labels = [f"{k[0]}\n{k[1].upper()}" for k in test_data.keys()]
    # bp = ax_bp.boxplot(all_scores, labels=all_labels, patch_artist=True, widths=0.4)
    # colors_list = [MODEL_COLORS.get(k[0], "#999") for k in test_data.keys()]
    # for patch, color in zip(bp["boxes"], colors_list):
    #     patch.set_facecolor(color)
    #     patch.set_alpha(0.6)
    # ax_bp.set_ylabel("Cosine Similarity")
    # ax_bp.set_title("Rozkład podobieństwa semantycznego — Box Plot")
    # ax_bp.grid(axis="y", alpha=0.3)
    # plt.tight_layout()
    # plt.savefig(os.path.join(OUTPUT_DIR, "06b_similarity_boxplot.png"))
    # plt.close()
    # print("  ✓ 06b_similarity_boxplot.png")


# --- Wykres 7: Similarity vs Rank (zakomentowany) ---
# W obecnym pipeline (TOP_K_RETRIEVER=1 + reranker) model zawsze otrzymuje
# dokładnie 1 chunk, więc pozycja w rankingu FAISS nie wpływa na to,
# co model "widzi". Korelacja rank↔similarity byłaby artefaktem, nie
# miarą jakości. Wykres ma sens tylko gdy model dostaje wszystkie top-k.
#
# def plot_7_similarity_vs_rank(test_data):
#     fig, ax = plt.subplots(figsize=(10, 6))
#     fig.suptitle("Korelacja pozycji trafienia RAG z podobieństwem odpowiedzi",
#                  fontsize=14, fontweight="bold")
#     for (model, domain, version), data in test_data.items():
#         pairs = data["rag_rank_sim_pairs"]
#         if not pairs:
#             continue
#         ranks = [p[0] for p in pairs]
#         sims = [p[1] for p in pairs]
#         color = MODEL_COLORS.get(model, "#999")
#         label = f"{model} — {domain.upper()}"
#         ax.scatter(ranks, sims, alpha=0.4, color=color, label=label,
#                    s=40, edgecolors="white", linewidth=0.5)
#     ax.set_xlabel("Pozycja trafienia w rankingu (1 = najwyżej)")
#     ax.set_ylabel("Cosine Similarity")
#     ax.set_xticks([1, 2, 3, 4, 5])
#     ax.legend(fontsize=9)
#     ax.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(os.path.join(OUTPUT_DIR, "07_similarity_vs_rank.png"))
#     plt.close()
#     print("  ✓ 07_similarity_vs_rank.png")


def print_hyperparams_table(training_data):
    """Wypisuje tabelę porównawczą hiperparametrów (v5)."""
    print("\n" + "=" * 90)
    print("TABELA PORÓWNAWCZA HIPERPARAMETRÓW (v5)")
    print("=" * 90)
    header = f"{'Model':<15} {'Domena':<8} {'LR':<12} {'LoRA r/α':<10} {'seq_len':<8} {'Epoki':<6} {'Końc. Eval Loss':<16}"
    print(header)
    print("-" * 90)

    for (model, domain, version), data in training_data.items():
        if version != "v5":
            continue
        lr = data.get("lr", "?")
        lora = f"{data.get('lora_r', '?')}/{data.get('lora_alpha', '?')}"
        seq = str(data.get("max_seq_len", "?"))
        epochs = str(data.get("epochs", "?"))
        eval_losses = [iv["eval_loss"] for iv in data["intervals"] if iv["eval_loss"] is not None]
        final_eval = f"{eval_losses[-1]:.4f}" if eval_losses else "N/A"
        print(f"{model:<15} {domain:<8} {lr:<12} {lora:<10} {seq:<8} {epochs:<6} {final_eval:<16}")

    print("=" * 90)


def print_test_summary(test_data):
    """Wypisuje podsumowanie wyników testowych."""
    print("\n" + "=" * 95)
    print("PODSUMOWANIE WYNIKÓW TESTÓW RAG")
    print("=" * 95)
    header = f"{'Model':<15} {'Domena':<8} {'Ver':<5} {'RAG Prec@k':<12} {'Avg Sim':<10} {'Hits':<6} {'n':<5} {'top_k':<6}"
    print(header)
    print("-" * 95)

    for (model, domain, version), data in test_data.items():
        meta = data["metadata"]
        prec = f"{meta.get('rag_precision_at_k', 0):.2f}"
        sim = f"{meta.get('avg_similarity_score', 0):.4f}"
        hits = str(meta.get("rag_hits_count", "?"))
        n = str(meta.get("num_questions", "?"))
        top_k = str(meta.get("top_k_retriever", "?"))
        print(f"{model:<15} {domain:<8} {version:<5} {prec:<12} {sim:<10} {hits:<6} {n:<5} {top_k:<6}")

    print("=" * 95)


# ─── MAIN ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  ANALYTICS-GRAPHS: Generowanie wykresów analitycznych")
    print("=" * 60)

    # 1. Parsowanie plików treningowych
    print("\n[1/3] Parsowanie plików treningowych...")
    training_data = {}
    for key, filepath in TRAINING_FILES.items():
        if not os.path.exists(filepath):
            print(f"  ⚠ Brak pliku: {filepath}")
            continue
        training_data[key] = parse_training_file(filepath)
        model, domain, ver = key
        n_intervals = len(training_data[key]["intervals"])
        print(f"  ✓ {model} / {domain} ({ver}): {n_intervals} interwałów")

    # 2. Parsowanie plików testowych
    print("\n[2/3] Parsowanie plików testowych...")
    test_data = {}
    for key, filepath in TEST_FILES.items():
        if not os.path.exists(filepath):
            print(f"  ⚠ Brak pliku: {filepath}")
            continue
        test_data[key] = parse_test_file(filepath)
        model, domain, ver = key
        n_results = len(test_data[key]["results"])
        print(f"  ✓ {model} / {domain} ({ver}): {n_results} pytań")

    # 3. Generowanie wykresów
    print(f"\n[3/3] Generowanie wykresów do: {OUTPUT_DIR}")
    plot_1_loss_curves(training_data)
    plot_2_cross_model_eval_loss(training_data)
    plot_3_cross_domain_eval_loss(training_data)
    plot_4_rag_precision(test_data)
    plot_5_avg_similarity(test_data)
    plot_6_similarity_distribution(test_data)
    # plot_7_similarity_vs_rank(test_data)  # zakomentowany — patrz komentarz przy definicji

    # 4. Tabele podsumowujące
    print_hyperparams_table(training_data)
    print_test_summary(test_data)

    print(f"\n✅ Wszystkie wykresy zapisane w: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
