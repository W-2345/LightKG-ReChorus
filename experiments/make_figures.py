"""Generate report figures from collected ReChorus experiment metrics."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics.csv"
OUT_DIR = ROOT / "results" / "plots"

MODEL_ORDER = ["LightKG", "KDA", "SLRCPlus", "CFKG"]
DATASET_LABELS = {
    "Grocery_and_Gourmet_Food": "Grocery",
    "ml-1m": "ML-1M",
}
COLORS = {
    "LightKG": "#2563eb",
    "KDA": "#f97316",
    "SLRCPlus": "#16a34a",
    "CFKG": "#9333ea",
}


def load_metrics():
    with METRICS.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in (
            "HR@5",
            "NDCG@5",
            "HR@10",
            "NDCG@10",
            "HR@20",
            "NDCG@20",
            "avg_train_sec",
            "params",
        ):
            row[key] = float(row[key]) if row[key] != "" else np.nan
    return rows


def draw_architecture():
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    boxes = [
        (0.2, 2.8, 2.1, 1.2, "CKG / KGReader\ninteractions + KG", "#e0f2fe"),
        (2.9, 2.8, 2.2, 1.2, "User / Entity\nEmbeddings", "#dcfce7"),
        (5.7, 2.8, 2.6, 1.2, "Linear Propagation\nscalar relation × degree", "#fef3c7"),
        (9.0, 2.8, 2.4, 1.2, "Layer Mean Pooling\nL = 2", "#ede9fe"),
        (2.9, 0.4, 2.8, 1.1, "Local Graph Contrastive\nA and A² on sampled nodes", "#ffedd5"),
        (8.8, 0.4, 2.6, 1.1, "BPR Ranking Loss", "#fee2e2"),
    ]
    for x, y, width, height, label, color in boxes:
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.06,rounding_size=0.15",
            linewidth=1.3,
            edgecolor="#334155",
            facecolor=color,
        )
        ax.add_patch(box)
        ax.text(
            x + width / 2,
            y + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=10.5,
        )

    arrows = [
        ((2.3, 3.4), (2.9, 3.4)),
        ((5.1, 3.4), (5.7, 3.4)),
        ((8.3, 3.4), (9.0, 3.4)),
        ((4.0, 2.8), (4.3, 1.5)),
        ((10.2, 2.8), (10.1, 1.5)),
    ]
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=1.4,
                color="#475569",
                connectionstyle="arc3,rad=0.08",
            )
        )
    ax.text(
        6,
        4.65,
        "LightKG in ReChorus: model and loss data flow",
        ha="center",
        va="center",
        fontsize=14,
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "lightkg_architecture.png", dpi=180)
    plt.close(fig)


def draw_equations():
    equations = {
        "equation_propagation.png": (
            r"$a_{v,u}=\rho_{r(v,u)}\,d_vd_u,\qquad "
            r"e_v^{(l+1)}=\sum_{u\in N(v)}a_{v,u}e_u^{(l)}$"
        ),
        "equation_similarity.png": (
            r"$s_{ij}=1-(A^2+A)_{ij}\,d_id_j$"
        ),
    }
    for filename, formula in equations.items():
        fig = plt.figure(figsize=(8.4, 1.15))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            formula,
            ha="center",
            va="center",
            fontsize=23,
            color="#111827",
        )
        fig.savefig(
            OUT_DIR / filename,
            dpi=220,
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.08,
        )
        plt.close(fig)


def plot_accuracy(rows):
    datasets = ["Grocery_and_Gourmet_Food", "ml-1m"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for col, dataset in enumerate(datasets):
        subset = [row for row in rows if row["dataset"] == dataset]
        models = [model for model in MODEL_ORDER if any(r["model"] == model for r in subset)]
        lookup = {row["model"]: row for row in subset}
        x = np.arange(len(models))
        width = 0.36
        hr = [lookup[model]["HR@10"] for model in models]
        ndcg = [lookup[model]["NDCG@10"] for model in models]

        ax = axes[0, col]
        ax.bar(x - width / 2, hr, width, label="HR@10", color="#3b82f6")
        ax.bar(x + width / 2, ndcg, width, label="NDCG@10", color="#22c55e")
        ax.set_title(f"{DATASET_LABELS[dataset]} accuracy")
        ax.set_xticks(x, models)
        ax.set_ylim(0, max(hr + ndcg) * 1.25)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()

        ax = axes[1, col]
        times = [lookup[model]["avg_train_sec"] for model in models]
        ax.bar(x, times, color=[COLORS.get(model, "#64748b") for model in models])
        ax.set_title(f"{DATASET_LABELS[dataset]} training efficiency")
        ax.set_ylabel("Average seconds / epoch")
        ax.set_xticks(x, models)
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Accuracy and training efficiency under the same budget", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "accuracy_efficiency.png", dpi=180)
    plt.close(fig)


def plot_parameters(rows):
    datasets = ["Grocery_and_Gourmet_Food", "ml-1m"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, dataset in zip(axes, datasets):
        subset = [row for row in rows if row["dataset"] == dataset]
        models = [model for model in MODEL_ORDER if any(r["model"] == model for r in subset)]
        lookup = {row["model"]: row for row in subset}
        values = [lookup[model]["params"] / 1e6 for model in models]
        ax.bar(
            np.arange(len(models)),
            values,
            color=[COLORS.get(model, "#64748b") for model in models],
        )
        ax.set_xticks(np.arange(len(models)), models)
        ax.set_ylabel("Trainable parameters (million)")
        ax.set_title(DATASET_LABELS[dataset])
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Model parameter count", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "parameter_count.png", dpi=180)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_metrics()
    draw_architecture()
    draw_equations()
    plot_accuracy(rows)
    plot_parameters(rows)
    print("Generated figures in", OUT_DIR)


if __name__ == "__main__":
    main()
