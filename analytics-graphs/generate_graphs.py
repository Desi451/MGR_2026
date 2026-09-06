import json
import os
import re
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN_BASE_DIR = "d:/MGR_2026/model_training"
OUTPUT_DIR = "d:/MGR_2026/analytics-graphs/output"
LOSS_CURVES_DIR = "01_loss_curves"

MODELS = {
    "Bielik": "bielik_new",
    "PLLuM": "pllum_new",
    "EuroLLM": "eurollm_new",
}

DOMAINS = ["uokik", "rynek", "opieka_v2"]

LEARNING_RATES = ["2e-5", "3e-5", "4e-5"]

PROTOCOL = {
    "lora_r": 32,
    "lora_alpha": 32,
    "max_seq_len": 800,
    "epochs": 3,
    "batch_size": 2,
    "grad_accum": 16,
    "weight_decay": 0.05,
}

LR_COLORS = {
    "2e-5": "#3498DB",
    "3e-5": "#E67E22",
    "4e-5": "#C0392B",
    "5e-5": "#8E44AD",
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


def parse_training_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    fields = {
        "lora_r": (r"Ranga LoRA \(r\):\s*(\d+)", int),
        "lora_alpha": (r"Alpha LoRA:\s*(\d+)", int),
        "max_seq_len": (r"Maksymalna długość sekwencji:\s*(\d+)", int),
        "epochs": (r"Liczba epok:\s*(\d+)", int),
        "batch_size": (r"Rozmiar batcha \(trening\):\s*(\d+)", int),
        "grad_accum": (r"Kroki akumulacji gradientu:\s*(\d+)", int),
        "weight_decay": (r"Zanikanie wagi \(weight decay\):\s*([\d.]+)", float),
        "lr": (r"Współczynnik uczenia:\s*([\d.e\-]+)", str),
    }

    result = {"path": filepath, "domain": None, "output_dir": None, "run_tag": None}
    for name, (pattern, cast) in fields.items():
        m = re.search(pattern, content)
        result[name] = cast(m.group(1)) if m else None

    m = re.search(r"dataset_(.+?)_with_ctx\.jsonl", content)
    if m:
        result["domain"] = m.group(1)

    m = re.search(r"Katalog wyjściowy:\s*(.+)", content)
    if m:
        result["output_dir"] = m.group(1).strip().replace("\\", "/")
        result["run_tag"] = os.path.basename(result["output_dir"].rstrip("/"))

    return result


def load_trainer_state(output_dir):
    if not output_dir:
        return None

    states = glob.glob(os.path.join(output_dir, "checkpoint-*", "trainer_state.json"))
    if not states:
        return None

    def checkpoint_step(path):
        return int(re.search(r"checkpoint-(\d+)", path.replace("\\", "/")).group(1))

    with open(max(states, key=checkpoint_step), "r", encoding="utf-8") as f:
        state = json.load(f)

    history = state["log_history"]
    return {
        "train": [(x["step"], x["loss"]) for x in history if "loss" in x],
        "eval": [(x["step"], x["eval_loss"]) for x in history if "eval_loss" in x],
        "best_metric": state.get("best_metric"),
        "max_steps": state.get("max_steps") or state.get("global_step"),
    }


def lr_label(raw):
    return f"{float(raw) * 1e5:g}e-5" if raw else None


def discover_trainings():
    grid = {}
    warnings = []

    for model_label, model_dir in MODELS.items():
        pattern = os.path.join(TRAIN_BASE_DIR, model_dir, "training_results", "*.txt")

        for path in sorted(glob.glob(pattern)):
            training = parse_training_file(path)
            lr = lr_label(training["lr"])
            if training["domain"] not in DOMAINS or lr not in LEARNING_RATES:
                continue

            cell = f"{model_label} / {training['domain']} @{lr}"
            mismatch = [f"{p}={training[p]}" for p, v in PROTOCOL.items() if training[p] != v]
            if mismatch:
                warnings.append(f"{cell}: poza protokołem ({', '.join(mismatch)}) — "
                                f"pominięty [{training['run_tag']}]")
                continue

            training["curve"] = load_trainer_state(training["output_dir"])
            if training["curve"] is None:
                warnings.append(f"{cell}: brak trainer_state.json w {training['output_dir']} — "
                                f"pominięty")
                continue

            key = (model_label, training["domain"], lr)
            if key in grid:
                warnings.append(f"{cell}: dwa przebiegi protokołowe, użyto nowszego "
                                f"[{os.path.basename(path)}]")
            grid[key] = training

    return grid, warnings


def draw_loss_panel(ax, lr, curve):
    color = LR_COLORS.get(lr, "#333")

    ax.plot([s for s, _ in curve["train"]], [v for _, v in curve["train"]],
            "o--", color=color, linewidth=1.3, markersize=4, alpha=0.4,
            label="trening", zorder=2)
    ax.plot([s for s, _ in curve["eval"]], [v for _, v in curve["eval"]],
            "o-", color=color, linewidth=2.6, markersize=7, label="walidacja", zorder=3)

    if curve["eval"]:
        best_step, best_value = min(curve["eval"], key=lambda point: point[1])
        ax.plot(best_step, best_value, "*", color=color, markersize=17,
                markeredgecolor="white", markeredgewidth=1.1, zorder=4,
                label=f"minimum walidacji: {best_value:.4f}")

    ax.set_title(f"LR = {lr}")
    ax.set_xlabel("Krok treningu")
    ax.set_ylabel("Strata")
    ax.set_xlim(0, curve["max_steps"] * 1.02)
    ax.legend(fontsize=9, frameon=False)
    ax.grid(True, alpha=0.3)


def make_panel_axes(fig, count):
    if count == 3:
        gs = fig.add_gridspec(2, 4)
        return [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]),
                fig.add_subplot(gs[1, 1:3])]

    gs = fig.add_gridspec(1, count)
    return [fig.add_subplot(gs[0, i]) for i in range(count)]


def plot_loss_curves(grid):
    for model in MODELS:
        model_slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
        target_dir = os.path.join(OUTPUT_DIR, LOSS_CURVES_DIR, model_slug)
        os.makedirs(target_dir, exist_ok=True)

        for domain in DOMAINS:
            runs = [(lr, grid[(model, domain, lr)]) for lr in LEARNING_RATES
                    if (model, domain, lr) in grid]
            if not runs:
                print(f"  {model} / {domain}: brak przebiegów — wykres pominięty")
                continue

            figsize = (10.4, 7.6) if len(runs) == 3 else (5.2 * len(runs), 3.8)
            fig = plt.figure(figsize=figsize)
            for ax, (lr, training) in zip(make_panel_axes(fig, len(runs)), runs):
                draw_loss_panel(ax, lr, training["curve"])

            plt.tight_layout()
            plt.savefig(os.path.join(target_dir, f"{domain}.png"))
            plt.close()
            print(f"  {LOSS_CURVES_DIR}/{model_slug}/{domain}.png "
                  f"[{', '.join(lr for lr, _ in runs)}]")


def print_lr_grid_table(grid):
    width = 26 + 11 * len(LEARNING_RATES) + 12
    print("\n" + "=" * width)
    print("SIATKA ABLACJI LEARNING RATE — najniższa strata walidacyjna")
    print("=" * width)
    print(f"{'Model':<13} {'Domena':<11}" + "".join(f" {lr:>10}" for lr in LEARNING_RATES)
          + f" {'Δ skrajne':>11}")
    print("-" * width)

    for model in MODELS:
        for domain in DOMAINS:
            losses = {}
            for lr in LEARNING_RATES:
                training = grid.get((model, domain, lr))
                losses[lr] = training["curve"]["best_metric"] if training else None

            present = [v for v in losses.values() if v is not None]
            if not present:
                continue

            best = min(present)
            row = f"{model:<13} {domain:<11}"
            for lr in LEARNING_RATES:
                value = losses[lr]
                row += f" {'—':>10}" if value is None else f" {value:>9.4f}{'*' if value == best else ' '}"

            if len(present) < 2:
                print(row + f" {'—':>11}")
            else:
                print(row + f" {present[0] - present[-1]:>11.4f}")


def main():
    grid, warnings = discover_trainings()
    for w in warnings:
        print(f"  {w}")
    if not grid:
        return

    plot_loss_curves(grid)
    print_lr_grid_table(grid)


if __name__ == "__main__":
    main()
