#!/usr/bin/env python
"""
Generate high-resolution (300 DPI) benchmark visualization for OncoVariant v2.0
from reports/nt_benchmark.json -> reports/oncovariant_v2_benchmark.png.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_benchmark_figure():
    project_root = Path(__file__).resolve().parent.parent
    bench_path = project_root / "reports" / "nt_benchmark.json"
    out_path = project_root / "reports" / "oncovariant_v2_benchmark.png"

    if not bench_path.exists():
        raise FileNotFoundError(f"Benchmark JSON not found: {bench_path}")

    with open(bench_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    history = data["history"]
    test = data["test_metrics_chr21_22"]
    baseline_auc = data.get("baseline_cnn_bilstm_test_auc", 0.6058)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_auc = [h["auc_roc"] for h in history]
    val_snp_auc = [h["snp_only_auc_roc"] for h in history]
    val_auprc = [h["auprc"] for h in history]

    plt.rcParams.update({
        "figure.facecolor": "#080b0f",
        "axes.facecolor": "#0c1118",
        "axes.edgecolor": "#1e293b",
        "axes.labelcolor": "#cbd5e1",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f8fafc",
        "grid.color": "#1e293b",
        "font.family": "DejaVu Sans",
    })

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=300)
    fig.suptitle(
        "OncoVariant v2.0 — Siamese Nucleotide Transformer v2-50M + LoRA (r=8)\n"
        "Zero-Leakage Chromosome Split (Train: Chr 1-20 | Val: Chr 8-9 | Test: Chr 21-22)",
        fontsize=14,
        fontweight="bold",
        color="#9eff00",
        y=0.98,
    )

    # Panel 1: Train vs Val Loss
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, marker="o", lw=2.4, color="#38bdf8", label="Train Loss (Chr 1-20)")
    ax.plot(epochs, val_loss, marker="s", lw=2.4, color="#f43f5e", label="Val Loss (Chr 8-9)")
    ax.set_title("1. Training & Validation BCE Loss", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(facecolor="#080b0f", edgecolor="#334155", fontsize=9)

    # Panel 2: Validation AUC-ROC / SNP-Only AUC / AUPRC
    ax = axes[0, 1]
    ax.plot(epochs, val_auc, marker="o", lw=2.5, color="#9eff00", label="Val AUC-ROC (Overall)")
    ax.plot(epochs, val_snp_auc, marker="^", lw=2.2, color="#38bdf8", label="Val AUC-ROC (SNP-Only)")
    ax.plot(epochs, val_auprc, marker="s", lw=2.0, color="#f59e0b", linestyle="--", label="Val AUPRC")
    for e, v in zip(epochs, val_auc):
        ax.annotate(f"{v:.4f}", (e, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color="#9eff00")
    ax.set_title("2. Independent Validation Progression (Chr 8 & 9)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.75, 0.98)
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(facecolor="#080b0f", edgecolor="#334155", fontsize=9, loc="lower right")

    # Panel 3: Ablation Comparison (Baseline v1 vs OncoVariant v2 on Unseen Chr 21 & 22)
    ax = axes[1, 0]
    labels = ["Random\nBaseline", "v1: CNN-BiLSTM\n(101bp Scratch)", "v2: NT-v2-50M+LoRA\n(SNP-Only, 510bp)", "v2: NT-v2-50M+LoRA\n(Overall, 510bp)"]
    values = [0.5000, baseline_auc, test["snp_only_auc_roc"], test["auc_roc"]]
    colors = ["#475569", "#f59e0b", "#38bdf8", "#9eff00"]
    bars = ax.bar(labels, values, color=colors, width=0.56, edgecolor="#0f172a", linewidth=1.2)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#f8fafc",
        )
    ax.set_title("3. Ablation Benchmark on Unseen Test (Chr 21 & 22)", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel("AUC-ROC")
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    # Panel 4: Complete Held-Out Clinical Metrics Breakdown (Chr 21 & 22)
    ax = axes[1, 1]
    m_labels = ["Overall\nAUC-ROC", "Overall\nAUPRC", "SNP-Only\nAUC-ROC", "F1-Score", "Precision", "Sensitivity", "Specificity"]
    m_vals = [
        test["auc_roc"],
        test["auprc"],
        test["snp_only_auc_roc"],
        test["f1"],
        test["precision"],
        test["sensitivity"],
        test["specificity"],
    ]
    m_colors = ["#9eff00", "#84cc16", "#38bdf8", "#10b981", "#a78bfa", "#f472b6", "#fbbf24"]
    y_pos = np.arange(len(m_labels))
    hbars = ax.barh(y_pos, m_vals, color=m_colors, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Score")
    ax.set_title(f"4. Final Held-Out Clinical Metrics (Chr 21-22, n={test['num_samples']:,})", fontsize=11, fontweight="bold", pad=10)
    for bar, val in zip(hbars, m_vals):
        ax.text(val + 0.012, bar.get_y() + bar.get_height() / 2.0, f"{val:.4f}", va="center", fontsize=9, fontweight="bold", color="#f8fafc")
    ax.grid(True, axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved high-resolution report figure to: {out_path}")


if __name__ == "__main__":
    generate_benchmark_figure()
