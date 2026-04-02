"""Run Day 2: feature engineering → build feature_matrix.parquet."""
import sys
sys.path.insert(0, ".")

from pathlib import Path
from src.utils.io import load_config, save_parquet
from src.data.encode_loader import load_peaks
from src.data.genome_loader import load_exon_annotations, extract_tss
from src.data.tcga_loader import load_and_process_psi, align_psi_to_exons
from src.features.mapping import build_enhancer_exon_map
from src.features.enhancer_features import aggregate_enhancer_features, merge_all_features

cfg = load_config("config.yaml")
chromosomes = cfg["mapping"]["chromosomes"]

# --- Load peaks ---
print("\n=== Loading ENCODE peaks ===")
encode_dir = Path(cfg["paths"]["encode_dir"])
h3k_path   = next(encode_dir.glob("*H3K27ac*.bed*"))
atac_path  = next(encode_dir.glob("*ATAC*.bed*"))
h3k_df     = load_peaks(h3k_path)
atac_df    = load_peaks(atac_path)
print(f"H3K27ac: {len(h3k_df):,} peaks")
print(f"ATAC-seq: {len(atac_df):,} peaks")

# --- Load annotations ---
print("\n=== Loading GTF annotations ===")
gtf_path = Path(cfg["paths"]["gencode_dir"]) / cfg["gencode"]["gtf_filename"]
exon_df  = load_exon_annotations(gtf_path, chromosomes=chromosomes)
tss_df   = extract_tss(gtf_path, chromosomes=chromosomes)

# --- Enhancer-exon mapping ---
print("\n=== Building enhancer-exon map ===")
enh_exon_map = build_enhancer_exon_map(
    tss_df=tss_df,
    exon_annotations=exon_df,
    h3k27ac_df=h3k_df,
    atac_df=atac_df,
    window_kb=cfg["mapping"]["window_kb"],
    output_path=cfg["output"]["enhancer_exon_map"],
)

# --- Aggregate enhancer features per exon ---
print("\n=== Aggregating enhancer features per exon ===")
enhancer_agg = aggregate_enhancer_features(enh_exon_map)

# --- Basic exon features (no FASTA needed) ---
print("\n=== Building minimal exon feature table (no FASTA) ===")
import pandas as pd
exon_features = exon_df[["exon_id","gene_id","gene_name","Chromosome","Start","End","Strand"]].copy()
exon_features["exon_length"] = exon_features["End"] - exon_features["Start"]
exon_features = exon_features.set_index("exon_id")
save_parquet(exon_features, cfg["output"]["exon_features"])

# --- Load PSI ---
print("\n=== Loading PSI data ===")
psi_path = Path(cfg["paths"]["tcga_dir"]) / cfg["tcga"]["psi_filename"]
psi = load_and_process_psi(
    raw_path=psi_path,
    min_samples=cfg["tcga"]["min_samples"],
    output_path=cfg["output"]["psi_matrix"],
)
psi_mean = align_psi_to_exons(psi, exon_features)

# --- Merge ---
print("\n=== Merging into feature matrix ===")
feature_matrix = merge_all_features(
    exon_features=exon_features,
    enhancer_agg=enhancer_agg,
    psi_mean=psi_mean,
    output_path=cfg["output"]["feature_matrix"],
)

print(f"\nFeature matrix shape: {feature_matrix.shape}")
print(feature_matrix.describe(include="number").T[["mean","std","min","max"]].to_string())
print("\nDay 2 done.")
