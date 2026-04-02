"""Run Day 6: generate interpretation tables, figures, and written summary."""
import sys
sys.path.insert(0, ".")

import json
import matplotlib
matplotlib.use("Agg")  # headless — save to files
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from pathlib import Path

from src.utils.io import load_config, load_parquet
from src.reports.interpret import (
    top_enhancer_exon_associations,
    chromosome_coverage_summary,
    gene_level_summary,
    generate_summary_text,
    FIGURES_DIR,
)

cfg = load_config("config.yaml")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
reports_dir = Path("reports")
reports_dir.mkdir(exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
print("=== Loading data ===")
feature_matrix = load_parquet(cfg["output"]["feature_matrix"])
enh_map        = load_parquet(cfg["output"]["enhancer_exon_map"])

with open(cfg["output"]["model_metrics"]) as f:
    metrics = json.load(f)

print(f"Feature matrix : {feature_matrix.shape}")
print(f"Enhancer map   : {enh_map.shape}")

# ── 1. Top enhancer-exon associations ─────────────────────────────────────────
print("\n=== Top enhancer-exon associations ===")
top_assoc = top_enhancer_exon_associations(enh_map, feature_matrix, top_n=20)
print(top_assoc[["gene_name", "Chromosome", "distance_to_tss",
                  "h3k27ac_signal", "mean_psi"]].round(3).to_string(index=False))
top_assoc.to_csv("reports/top_enhancer_exon_associations.csv", index=False)
print("Saved: reports/top_enhancer_exon_associations.csv")

# ── 2. Chromosome coverage ─────────────────────────────────────────────────────
print("\n=== Chromosome coverage ===")
chrom_df = chromosome_coverage_summary(feature_matrix, enh_map)
print(chrom_df.to_string())
chrom_df.to_csv("reports/chromosome_coverage.csv")
print("Saved: reports/chromosome_coverage.csv")

# ── 3. Gene-level summary ──────────────────────────────────────────────────────
print("\n=== Top genes by H3K27ac signal ===")
gene_df = gene_level_summary(feature_matrix, top_n=30)
print(gene_df.round(3).to_string(index=False))
gene_df.to_csv("reports/top_genes_by_h3k27ac.csv", index=False)
print("Saved: reports/top_genes_by_h3k27ac.csv")

# ── 4. Written summary ─────────────────────────────────────────────────────────
print("\n=== Writing MVP summary ===")
summary_text = generate_summary_text(metrics)
print(summary_text)
with open("reports/mvp_summary.txt", "w") as f:
    f.write(summary_text)
print("Saved: reports/mvp_summary.txt")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

labelled = feature_matrix.dropna(subset=["mean_psi"]).copy()
labelled[["n_enhancers","mean_h3k27ac","mean_atac","min_distance"]] = (
    labelled[["n_enhancers","mean_h3k27ac","mean_atac","min_distance"]].fillna(0)
)

# ── Figure 1: PSI distribution ─────────────────────────────────────────────────
print("\n=== Generating Figure 1: PSI distribution ===")
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(labelled["mean_psi"], bins=60, color="steelblue",
        edgecolor="white", linewidth=0.3, density=True)
ax.set_xlabel("Mean PSI (across 573 LUAD samples)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title(f"PSI distribution — {len(labelled):,} exons × 573 TCGA-LUAD samples", fontsize=12)
ax.axvline(labelled["mean_psi"].mean(), color="red", linestyle="--",
           label=f"mean = {labelled['mean_psi'].mean():.2f}")
ax.legend()
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig1_psi_distribution.png", dpi=150)
plt.close()
print("Saved: reports/figures/fig1_psi_distribution.png")

# ── Figure 2: Model comparison — all CV strategies ─────────────────────────────
print("=== Generating Figure 2: Model comparison ===")
models   = ["Model A\n(Ridge,\nexon only)", "Model B\n(Ridge,\n+enhancers)", "Model C\n(HGBR,\n+enhancers)"]
random_r2 = [
    metrics["cv"]["model_a"]["cv_r2_mean"],
    metrics["cv"]["model_b"]["cv_r2_mean"],
    metrics["cv"]["model_c_shuffled"]["cv_r2_mean"],
]
gene_r2  = [
    metrics["gene_holdout"]["model_a"]["cv_r2_mean"],
    metrics["gene_holdout"]["model_b"]["cv_r2_mean"],
    metrics["gene_holdout"]["model_c"]["cv_r2_mean"],
]

x = np.arange(3)
w = 0.35
fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - w/2, random_r2, w, label="Random CV (leaky)", color="steelblue",  alpha=0.85)
b2 = ax.bar(x + w/2, gene_r2,   w, label="Gene-holdout CV (honest)", color="coral", alpha=0.85)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10)
ax.set_ylabel("CV R²", fontsize=12)
ax.set_title("Model comparison: Random CV vs Gene-holdout CV", fontsize=12)
ax.legend(fontsize=10)
for bar in list(b1) + list(b2):
    v = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2,
            v + 0.004 if v >= 0 else v - 0.006,
            f"{v:+.3f}", ha="center", fontsize=8)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig2_model_comparison.png", dpi=150)
plt.close()
print("Saved: reports/figures/fig2_model_comparison.png")

# ── Figure 3: Feature importance (Model B — the honest winner) ─────────────────
print("=== Generating Figure 3: Feature importance ===")
imp = pd.DataFrame(metrics["permutation_importance"])
imp = imp.sort_values("importance_mean", ascending=True)

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(imp["feature"], imp["importance_mean"],
        xerr=imp["importance_std"],
        color="steelblue", ecolor="black", capsize=3, alpha=0.85)
ax.set_xlabel("Mean R² decrease (permutation importance)", fontsize=11)
ax.set_title("Model B feature importance — Ridge + enhancers", fontsize=12)
ax.axvline(0, color="black", linewidth=0.6)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig3_feature_importance.png", dpi=150)
plt.close()
print("Saved: reports/figures/fig3_feature_importance.png")

# ── Figure 4: H3K27ac signal vs PSI scatter (gene level) ──────────────────────
print("=== Generating Figure 4: H3K27ac vs PSI ===")
gene_agg = (
    labelled
    .groupby("gene_name")
    .agg(mean_psi=("mean_psi","mean"),
         mean_h3k27ac=("mean_h3k27ac","mean"),
         n_enhancers=("n_enhancers","mean"))
    .reset_index()
)
fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(gene_agg["mean_h3k27ac"], gene_agg["mean_psi"],
                c=gene_agg["n_enhancers"], cmap="viridis",
                alpha=0.4, s=8, vmax=100)
plt.colorbar(sc, ax=ax, label="Mean n_enhancers per gene")
r = float(np.corrcoef(gene_agg["mean_h3k27ac"], gene_agg["mean_psi"])[0,1])
ax.set_xlabel("Mean H3K27ac signal (per gene)", fontsize=11)
ax.set_ylabel("Mean PSI (per gene)", fontsize=11)
ax.set_title(f"H3K27ac vs PSI at gene level  (Pearson r = {r:.3f})\n"
             f"n = {len(gene_agg):,} genes", fontsize=11)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig4_h3k27ac_vs_psi.png", dpi=150)
plt.close()
print("Saved: reports/figures/fig4_h3k27ac_vs_psi.png")

# ── Figure 5: Chromosome coverage bar ─────────────────────────────────────────
print("=== Generating Figure 5: Chromosome coverage ===")
chrom_plot = chrom_df.head(23)  # chr1-22 + chrX
fig, ax = plt.subplots(figsize=(12, 4))
x_pos = np.arange(len(chrom_plot))
ax.bar(x_pos, chrom_plot["labelled_exons"], label="Labelled exons", color="steelblue", alpha=0.8)
ax.set_xticks(x_pos)
ax.set_xticklabels(chrom_plot.index, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Count", fontsize=11)
ax.set_title("Labelled exons per chromosome", fontsize=12)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "fig5_chromosome_coverage.png", dpi=150)
plt.close()
print("Saved: reports/figures/fig5_chromosome_coverage.png")

# ── Figure 6: Summary slide (4-panel) ──────────────────────────────────────────
print("=== Generating Figure 6: 4-panel summary slide ===")
fig = plt.figure(figsize=(14, 9))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# Panel A: PSI distribution
ax_a = fig.add_subplot(gs[0, 0])
ax_a.hist(labelled["mean_psi"], bins=50, color="steelblue",
          edgecolor="white", linewidth=0.3, density=True)
ax_a.axvline(labelled["mean_psi"].mean(), color="red", linestyle="--", linewidth=1.5)
ax_a.set_xlabel("Mean PSI"); ax_a.set_ylabel("Density")
ax_a.set_title("A) PSI distribution (TCGA-LUAD)", fontsize=11, fontweight="bold")

# Panel B: Model comparison (gene-holdout only)
ax_b = fig.add_subplot(gs[0, 1])
colors_b = ["steelblue", "#e87722", "forestgreen"]
bars_b = ax_b.bar(["Model A\n(exon)", "Model B\n(+enh)", "Model C\n(HGBR)"],
                  gene_r2, color=colors_b, alpha=0.85, width=0.5)
ax_b.axhline(0, color="black", linewidth=0.8)
for bar, v in zip(bars_b, gene_r2):
    ax_b.text(bar.get_x() + bar.get_width()/2,
              v + 0.001 if v >= 0 else v - 0.004,
              f"{v:+.4f}", ha="center", fontsize=9)
ax_b.set_ylabel("Gene-holdout CV R²")
ax_b.set_title("B) Honest gene-holdout R²", fontsize=11, fontweight="bold")

# Panel C: Feature importance
ax_c = fig.add_subplot(gs[1, 0])
imp_plot = imp.tail(6)  # top 6
ax_c.barh(imp_plot["feature"], imp_plot["importance_mean"],
          color="steelblue", alpha=0.85)
ax_c.set_xlabel("R² decrease")
ax_c.set_title("C) Feature importance (Model B)", fontsize=11, fontweight="bold")

# Panel D: H3K27ac vs PSI
ax_d = fig.add_subplot(gs[1, 1])
sample_n = min(5000, len(gene_agg))
s = gene_agg.sample(sample_n, random_state=42)
ax_d.scatter(s["mean_h3k27ac"], s["mean_psi"],
             alpha=0.3, s=5, color="steelblue")
ax_d.set_xlabel("Mean H3K27ac signal")
ax_d.set_ylabel("Mean PSI")
ax_d.set_title(f"D) H3K27ac vs PSI  (r={r:.3f})", fontsize=11, fontweight="bold")

fig.suptitle("ESMP1 MVP — Enhancer Activity & Alternative Splicing in LUAD",
             fontsize=13, fontweight="bold", y=1.01)
plt.savefig(FIGURES_DIR / "fig6_summary_slide.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: reports/figures/fig6_summary_slide.png")

print("\n=== Day 6 done ===")
print(f"Reports in : {reports_dir.resolve()}")
print(f"Figures in : {FIGURES_DIR.resolve()}")
