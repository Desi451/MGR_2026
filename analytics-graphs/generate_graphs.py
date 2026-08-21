# -*- coding: utf-8 -*-
"""
Skrypt analityczny do wizualizacji wyników treningów i testów RAG.
Komplet: 3 modele (Bielik-11B, PLLuM-8B, EuroLLM-9B) × 3 domeny (uokik, rynek, opieka_v2).

Pliki nie są wpisane na sztywno — skrypt sam wykrywa:
  * najnowszy test  test_{domena}_rag_*.json w katalogu test_results danego modelu,
  * przebieg treningu odpowiadający TESTOWANEMU wariantowi (metadata.model_tested
    z testu ↔ "Katalog wyjściowy:" z pliku treningowego), bo każda kombinacja
    model × domena ma po kilka seedów (s1/s2/s3).

Wykresy:
  1. Krzywe strat (train vs eval) — siatka model × domena
  2. Końcowy eval loss — porównanie modeli w obrębie domen
  3. Końcowy eval loss — porównanie domen w obrębie modeli
  4. RAG Precision@k per model × domena
  5. Avg Similarity Score per model × domena
  6. Rozkład similarity_score — siatka model × domena
  7. Scatter: similarity_score vs rag_best_match_rank (zakomentowany)
"""

import json
import os
import re
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── KONFIGURACJA ŚCIEŻEK ───────────────────────────────────────────────────

BASE_DIR = "d:/MGR_2026/model_training"
OUTPUT_DIR = "d:/MGR_2026/analytics-graphs/output"

# Etykieta modelu → katalog roboczy w model_training
MODELS = {
    "Bielik-11B": "bielik_new",
    "PLLuM-8B": "pllum_new",
    "EuroLLM-9B": "eurollm_new",
}

# Komplet domen bez opieki v1 (zastąpiona przez opieka_v2)
DOMAINS = ["uokik", "rynek", "opieka_v2"]

DOMAIN_LABELS = {
    "uokik": "UOKiK",
    "rynek": "RYNEK",
    "opieka": "OPIEKA",
    "opieka_v2": "OPIEKA v2",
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
    "opieka_v2": "#1ABC9C",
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
        "path": filepath,
        "final_train_loss": None,
        "training_duration_s": None,
        "intervals": [],  # lista {pct, step, train_loss, eval_loss}
        "lora_r": None,
        "lora_alpha": None,
        "lr": None,
        "max_seq_len": None,
        "epochs": None,
        "dataset_path": None,
        "domain": None,
        "output_dir": None,
        "run_tag": None,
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

    # Domena — nazwy plików PLLuM nie zawierają domeny, ale ścieżka datasetu zawsze
    m = re.search(r"Zbiór danych:\s*(.+)", content)
    if m:
        result["dataset_path"] = m.group(1).strip()
        d = re.search(r"dataset_(.+?)_with_ctx\.jsonl", result["dataset_path"])
        if d:
            result["domain"] = d.group(1)

    # Katalog wyjściowy = jednoznaczny identyfikator wariantu (np. model_uokik_v7_s3)
    m = re.search(r"Katalog wyjściowy:\s*(.+)", content)
    if m:
        result["output_dir"] = m.group(1).strip()
        result["run_tag"] = os.path.basename(result["output_dir"].replace("\\", "/").rstrip("/"))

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

    tested_dir = str(metadata.get("model_tested", ""))
    return {
        "path": filepath,
        "metadata": metadata,
        "results": results,
        "similarity_scores": similarity_scores,
        "rag_rank_sim_pairs": rag_ranks,
        "run_tag": os.path.basename(tested_dir.replace("\\", "/").rstrip("/")),
    }


# ─── AUTO-WYKRYWANIE PLIKÓW ─────────────────────────────────────────────────

def normalize_path(path):
    return path.replace("\\", "/").rstrip("/").lower()


def version_label(run_tag, domain):
    """model_uokik_v7_s3 → v7_s3 (sam znacznik wersji i seeda)."""
    if not run_tag:
        return "?"
    label = re.sub(rf"^model_{re.escape(domain)}_", "", run_tag)
    return label if label != run_tag else run_tag


def discover_datasets():
    """
    Buduje komplet par (model, domena) → {test, training}.
    Test: najnowszy plik test_{domena}_rag_*.json.
    Trening: przebieg, który wyprodukował dokładnie ten wariant modelu, który testowano.
    """
    discovered = {}
    warnings = []

    for model_label, model_dir in MODELS.items():
        test_dir = os.path.join(BASE_DIR, model_dir, "test_results")
        train_dir = os.path.join(BASE_DIR, model_dir, "training_results")

        # Indeks treningów: katalog wyjściowy → najnowszy plik treningowy
        trainings_by_output = {}
        trainings_by_domain = {}
        for path in sorted(glob.glob(os.path.join(train_dir, "*.txt"))):
            parsed = parse_training_file(path)
            if parsed["output_dir"]:
                trainings_by_output[normalize_path(parsed["output_dir"])] = parsed
            if parsed["domain"]:
                trainings_by_domain[parsed["domain"]] = parsed

        for domain in DOMAINS:
            matches = sorted(glob.glob(os.path.join(test_dir, f"test_{domain}_rag_*.json")))
            if not matches:
                warnings.append(f"{model_label} / {domain}: brak pliku testowego")
                continue

            test = parse_test_file(matches[-1])
            tested_dir = normalize_path(str(test["metadata"].get("model_tested", "")))
            training = trainings_by_output.get(tested_dir)

            if training is None:
                training = trainings_by_domain.get(domain)
                if training is not None:
                    warnings.append(
                        f"{model_label} / {domain}: brak treningu dla [{test['run_tag']}], "
                        f"użyto najnowszego [{training['run_tag']}]"
                    )
                else:
                    warnings.append(f"{model_label} / {domain}: brak pliku treningowego")

            discovered[(model_label, domain)] = {
                "test": test,
                "training": training,
                "version": version_label(test["run_tag"], domain),
            }

    return discovered, warnings


# ─── POMOCNIKI WYKRESÓW ─────────────────────────────────────────────────────

def final_eval_loss(training):
    """Ostatnia niepusta strata walidacyjna z przebiegu treningu."""
    if not training:
        return None
    losses = [iv["eval_loss"] for iv in training["intervals"] if iv["eval_loss"] is not None]
    return losses[-1] if losses else None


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


def make_grid(n_rows, n_cols, width, height):
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width * n_cols, height * n_rows), squeeze=False)
    return fig, axes


# ─── GENERATORY WYKRESÓW ────────────────────────────────────────────────────

def plot_1_loss_curves(discovered):
    """Wykres 1: Krzywe train/eval loss — siatka model × domena."""
    models = list(MODELS.keys())
    fig, axes = make_grid(len(models), len(DOMAINS), 5.8, 4.2)
    fig.suptitle("Przebieg funkcji strat w procesie dostrajania QLoRA",
                 fontsize=16, fontweight="bold", y=1.005)

    for r, model in enumerate(models):
        for c, domain in enumerate(DOMAINS):
            ax = axes[r][c]
            entry = discovered.get((model, domain))
            training = entry["training"] if entry else None

            if not training or not training["intervals"]:
                ax.text(0.5, 0.5, "brak danych", ha="center", va="center",
                        transform=ax.transAxes, color="#999", fontsize=12)
                ax.set_title(f"{model} — {DOMAIN_LABELS.get(domain, domain)}", fontsize=11)
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            intervals = training["intervals"]
            pcts = [iv["pct"] for iv in intervals]
            train_losses = [iv["train_loss"] for iv in intervals]
            eval_losses = [iv["eval_loss"] for iv in intervals]

            color = MODEL_COLORS.get(model, "#333")
            ax.plot(pcts, train_losses, "o-", color=color, label="Train Loss", linewidth=2, markersize=5)

            eval_pcts = [p for p, e in zip(pcts, eval_losses) if e is not None]
            eval_vals = [e for e in eval_losses if e is not None]
            if eval_vals:
                ax.plot(eval_pcts, eval_vals, "s--", color=color, alpha=0.7,
                        label="Eval Loss", linewidth=2, markersize=5)

            ax.set_title(f"{model} — {DOMAIN_LABELS.get(domain, domain)} ({entry['version']})", fontsize=11)
            ax.set_xlabel("Postęp treningu (%)")
            ax.set_ylabel("Loss")
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 105)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_loss_curves.png"))
    plt.close()
    print("  ✓ 01_loss_curves.png")


def plot_2_cross_model_eval_loss(discovered):
    """Wykres 2: Końcowy eval loss — porównanie modeli w obrębie każdej domeny."""
    series = []
    all_values = []
    for model in MODELS:
        values = [final_eval_loss(discovered.get((model, d), {}).get("training")) for d in DOMAINS]
        all_values += [v for v in values if v is not None]
        series.append((model, MODEL_COLORS.get(model, "#999"), values))

    if not all_values:
        print("  ⚠ Brak danych do wykresu 2 (cross-model eval loss)")
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    draw_grouped_bars(ax, [DOMAIN_LABELS.get(d, d) for d in DOMAINS], series, "{:.4f}", 0.004)
    ax.set_title("Końcowa wartość funkcji straty walidacyjnej\nporównanie modeli w obrębie domen")
    ax.set_ylabel("Validation Loss")
    ax.set_ylim(0, max(all_values) * 1.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_cross_model_eval_loss.png"))
    plt.close()
    print("  ✓ 02_cross_model_eval_loss.png")


def plot_3_cross_domain_eval_loss(discovered):
    """Wykres 3: Końcowy eval loss — porównanie domen w obrębie każdego modelu."""
    models = list(MODELS.keys())
    series = []
    all_values = []
    for domain in DOMAINS:
        values = [final_eval_loss(discovered.get((m, domain), {}).get("training")) for m in models]
        all_values += [v for v in values if v is not None]
        series.append((DOMAIN_LABELS.get(domain, domain), DOMAIN_COLORS.get(domain, "#999"), values))

    if not all_values:
        print("  ⚠ Brak danych do wykresu 3 (cross-domain eval loss)")
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    draw_grouped_bars(ax, models, series, "{:.4f}", 0.004)
    ax.set_title("Końcowa wartość funkcji straty walidacyjnej\nporównanie domen w obrębie modeli")
    ax.set_ylabel("Validation Loss")
    ax.set_ylim(0, max(all_values) * 1.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_cross_domain_eval_loss.png"))
    plt.close()
    print("  ✓ 03_cross_domain_eval_loss.png")


def retrieval_setup_label(discovered):
    """Buduje opis konfiguracji retrievera na podstawie metadanych testów."""
    top_ks = set()
    faiss_ks = set()
    rerankers = set()
    for entry in discovered.values():
        meta = entry["test"]["metadata"]
        top_ks.add(meta.get("top_k_retriever"))
        faiss_ks.add(meta.get("faiss_top_k"))
        rerankers.add(bool(meta.get("use_reranker")))

    top_k = top_ks.pop() if len(top_ks) == 1 else "k"
    metric = f"Precision@{top_k}"
    if len(rerankers) == 1 and True in rerankers and len(faiss_ks) == 1:
        return metric, f"reranking do {top_k} chunka z FAISS top-{faiss_ks.pop()}"
    return metric, "bez rerankingu"


def plot_4_rag_precision(discovered):
    """Wykres 4: RAG Precision@k per model × domena."""
    if not discovered:
        print("  ⚠ Brak danych do wykresu 4 (RAG precision)")
        return

    metric, setup = retrieval_setup_label(discovered)
    series = []
    for model in MODELS:
        values = []
        for domain in DOMAINS:
            entry = discovered.get((model, domain))
            values.append(entry["test"]["metadata"].get("rag_precision_at_k") if entry else None)
        series.append((model, MODEL_COLORS.get(model, "#999"), values))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    draw_grouped_bars(ax, [DOMAIN_LABELS.get(d, d) for d in DOMAINS], series, "{:.2f}", 0.012)
    ax.set_title(f"Trafność wyszukiwania kontekstu RAG ({metric})\n{setup} — 100 pytań testowych na zbiór")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.9, color="#2C3E50", linestyle="--", alpha=0.4, linewidth=1.2)
    ax.text(ax.get_xlim()[1], 0.9, " próg 0.90", va="center", fontsize=9, color="#2C3E50")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_rag_precision.png"))
    plt.close()
    print("  ✓ 04_rag_precision.png")


def plot_5_avg_similarity(discovered):
    """Wykres 5: Avg Similarity Score per model × domena."""
    if not discovered:
        print("  ⚠ Brak danych do wykresu 5 (avg similarity)")
        return

    series = []
    all_values = []
    for model in MODELS:
        values = []
        for domain in DOMAINS:
            entry = discovered.get((model, domain))
            values.append(entry["test"]["metadata"].get("avg_similarity_score") if entry else None)
        all_values += [v for v in values if v is not None]
        series.append((model, MODEL_COLORS.get(model, "#999"), values))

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


def plot_6_similarity_distribution(discovered):
    """Wykres 6: Rozkład similarity_score — siatka model × domena."""
    models = list(MODELS.keys())
    fig, axes = make_grid(len(models), len(DOMAINS), 6.0, 4.2)
    fig.suptitle("Rozkład podobieństwa semantycznego odpowiedzi\n(n=100 pytań testowych na zbiór)",
                 fontsize=16, fontweight="bold", y=1.005)

    for r, model in enumerate(models):
        for c, domain in enumerate(DOMAINS):
            ax = axes[r][c]
            entry = discovered.get((model, domain))
            scores = entry["test"]["similarity_scores"] if entry else []

            if not scores:
                ax.text(0.5, 0.5, "brak danych", ha="center", va="center",
                        transform=ax.transAxes, color="#999", fontsize=12)
                ax.set_title(f"{model} — {DOMAIN_LABELS.get(domain, domain)}", fontsize=11)
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            color = MODEL_COLORS.get(model, "#999")
            ax.hist(scores, bins=20, color=color, edgecolor="white", alpha=0.85)
            ax.axvline(x=np.mean(scores), color="#2C3E50", linestyle="--", linewidth=1.5,
                       label=f"Średnia: {np.mean(scores):.4f}")
            ax.set_title(f"{model} — {DOMAIN_LABELS.get(domain, domain)} ({entry['version']})", fontsize=11)
            ax.set_xlabel("Cosine Similarity")
            ax.set_ylabel("Liczba pytań")
            ax.legend(fontsize=9)
            ax.grid(axis="y", alpha=0.3)
            ax.set_xlim(0.7, 1.02)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "06_similarity_distribution.png"))
    plt.close()
    print("  ✓ 06_similarity_distribution.png")

    # --- Box Plot (zakomentowany na życzenie użytkownika) ---
    # fig_bp, ax_bp = plt.subplots(figsize=(12, 5.5))
    # keys = [k for k in discovered if discovered[k]["test"]["similarity_scores"]]
    # all_scores = [discovered[k]["test"]["similarity_scores"] for k in keys]
    # all_labels = [f"{k[0]}\n{DOMAIN_LABELS.get(k[1], k[1])}" for k in keys]
    # bp = ax_bp.boxplot(all_scores, labels=all_labels, patch_artist=True, widths=0.4)
    # for patch, k in zip(bp["boxes"], keys):
    #     patch.set_facecolor(MODEL_COLORS.get(k[0], "#999"))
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
# def plot_7_similarity_vs_rank(discovered):
#     fig, ax = plt.subplots(figsize=(10, 6))
#     fig.suptitle("Korelacja pozycji trafienia RAG z podobieństwem odpowiedzi",
#                  fontsize=14, fontweight="bold")
#     for (model, domain), entry in discovered.items():
#         pairs = entry["test"]["rag_rank_sim_pairs"]
#         if not pairs:
#             continue
#         ranks = [p[0] for p in pairs]
#         sims = [p[1] for p in pairs]
#         ax.scatter(ranks, sims, alpha=0.4, color=MODEL_COLORS.get(model, "#999"),
#                    label=f"{model} — {DOMAIN_LABELS.get(domain, domain)}",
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


def print_hyperparams_table(discovered):
    """Wypisuje tabelę porównawczą hiperparametrów testowanych wariantów."""
    print("\n" + "=" * 104)
    print("TABELA PORÓWNAWCZA HIPERPARAMETRÓW (warianty poddane testom)")
    print("=" * 104)
    header = (f"{'Model':<13} {'Domena':<11} {'Wariant':<9} {'LR':<10} {'LoRA r/α':<10} "
              f"{'seq_len':<8} {'Epoki':<6} {'Train Loss':<12} {'Eval Loss':<10}")
    print(header)
    print("-" * 104)

    for model in MODELS:
        for domain in DOMAINS:
            entry = discovered.get((model, domain))
            if not entry:
                continue
            training = entry["training"]
            if not training:
                print(f"{model:<13} {domain:<11} {entry['version']:<9} {'—':<10} {'—':<10} "
                      f"{'—':<8} {'—':<6} {'—':<12} {'brak treningu':<10}")
                continue
            lora = f"{training.get('lora_r', '?')}/{training.get('lora_alpha', '?')}"
            train_loss = training.get("final_train_loss")
            eval_loss = final_eval_loss(training)
            print(f"{model:<13} {domain:<11} {entry['version']:<9} "
                  f"{str(training.get('lr', '?')):<10} {lora:<10} "
                  f"{str(training.get('max_seq_len', '?')):<8} {str(training.get('epochs', '?')):<6} "
                  f"{(f'{train_loss:.4f}' if train_loss is not None else 'N/A'):<12} "
                  f"{(f'{eval_loss:.4f}' if eval_loss is not None else 'N/A'):<10}")

    print("=" * 104)


def print_test_summary(discovered):
    """Wypisuje podsumowanie wyników testowych."""
    print("\n" + "=" * 104)
    print("PODSUMOWANIE WYNIKÓW TESTÓW RAG")
    print("=" * 104)
    header = (f"{'Model':<13} {'Domena':<11} {'Wariant':<9} {'Prec@k':<9} {'Avg Sim':<10} "
              f"{'Hits':<6} {'n':<5} {'top_k':<6} {'Reranker':<9}")
    print(header)
    print("-" * 104)

    for model in MODELS:
        for domain in DOMAINS:
            entry = discovered.get((model, domain))
            if not entry:
                continue
            meta = entry["test"]["metadata"]
            print(f"{model:<13} {domain:<11} {entry['version']:<9} "
                  f"{meta.get('rag_precision_at_k', 0):<9.2f} {meta.get('avg_similarity_score', 0):<10.4f} "
                  f"{str(meta.get('rag_hits_count', '?')):<6} {str(meta.get('num_questions', '?')):<5} "
                  f"{str(meta.get('top_k_retriever', '?')):<6} "
                  f"{('tak' if meta.get('use_reranker') else 'nie'):<9}")

    print("=" * 104)


# ─── MAIN ───────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("  ANALYTICS-GRAPHS: Generowanie wykresów analitycznych")
    print(f"  Modele: {', '.join(MODELS)}")
    print(f"  Domeny: {', '.join(DOMAINS)}")
    print("=" * 70)

    print("\n[1/3] Wykrywanie plików treningowych i testowych...")
    discovered, warnings = discover_datasets()

    for (model, domain), entry in discovered.items():
        training = entry["training"]
        n_intervals = len(training["intervals"]) if training else 0
        print(f"  ✓ {model:<12} / {domain:<10} [{entry['version']}] "
              f"test: {os.path.basename(entry['test']['path'])} | "
              f"trening: {os.path.basename(training['path']) if training else 'BRAK'} ({n_intervals} interwałów)")

    for w in warnings:
        print(f"  ⚠ {w}")

    expected = len(MODELS) * len(DOMAINS)
    print(f"\n[2/3] Kompletność zestawu: {len(discovered)}/{expected} kombinacji model × domena")

    if not discovered:
        print("❗️ Brak jakichkolwiek danych — przerywam.")
        return

    print(f"\n[3/3] Generowanie wykresów do: {OUTPUT_DIR}")
    plot_1_loss_curves(discovered)
    plot_2_cross_model_eval_loss(discovered)
    plot_3_cross_domain_eval_loss(discovered)
    plot_4_rag_precision(discovered)
    plot_5_avg_similarity(discovered)
    plot_6_similarity_distribution(discovered)
    # plot_7_similarity_vs_rank(discovered)  # zakomentowany — patrz komentarz przy definicji

    print_hyperparams_table(discovered)
    print_test_summary(discovered)

    print(f"\n✅ Wszystkie wykresy zapisane w: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
