"""Distance-based enhancer → exon (gene) mapping.

Uses bioframe for interval overlap operations (pure Python / pandas, no C extensions).
"""

from __future__ import annotations

import bioframe
import pandas as pd

from src.utils.io import save_parquet


def map_enhancers_to_genes(
    tss_df: pd.DataFrame,
    h3k27ac_df: pd.DataFrame,
    atac_df: pd.DataFrame,
    window_kb: int = 500,
) -> pd.DataFrame:
    """Link H3K27ac enhancers to genes by TSS proximity.

    Args:
        tss_df      : columns — gene_id, gene_name, Chromosome, Strand, TSS (0-based)
        h3k27ac_df  : narrowPeak DataFrame from encode_loader.load_peaks()
        atac_df     : narrowPeak DataFrame from encode_loader.load_peaks()
        window_kb   : search window radius in kb (default 500)

    Returns a DataFrame with one row per (gene, enhancer) pair.
    """
    window_bp = window_kb * 1_000

    # Build TSS windows
    tss = tss_df.copy()
    tss["Start"] = (tss["TSS"] - window_bp).clip(lower=0).astype(int)
    tss["End"]   = (tss["TSS"] + window_bp).astype(int)

    # Prepare H3K27ac peaks with a unique enhancer ID
    h3k = h3k27ac_df[["Chromosome", "Start", "End", "signalValue"]].copy()
    h3k = h3k.rename(columns={"signalValue": "h3k27ac_signal"})
    h3k["enh_id"] = range(len(h3k))

    # bioframe overlap: tss windows ∩ H3K27ac peaks
    overlaps = bioframe.overlap(
        tss[["Chromosome", "Start", "End", "gene_id", "gene_name", "Strand", "TSS"]],
        h3k[["Chromosome", "Start", "End", "h3k27ac_signal", "enh_id"]],
        cols1=("Chromosome", "Start", "End"),
        cols2=("Chromosome", "Start", "End"),
        suffixes=("", "_enh"),
        how="inner",
    )

    if overlaps.empty:
        raise RuntimeError(
            "No H3K27ac peaks overlapped TSS windows. "
            "Check chromosome naming (must both use chr-prefix)."
        )

    # bioframe appends suffix to ALL right-side columns; rename to clean names
    result = overlaps.rename(columns={
        "Start_enh":          "enh_start",
        "End_enh":            "enh_end",
        "h3k27ac_signal_enh": "h3k27ac_signal",
        "enh_id_enh":         "enh_id",
    }).copy()
    result["enh_mid"] = ((result["enh_start"] + result["enh_end"]) // 2).astype(int)
    result["distance_to_tss"] = (result["enh_mid"] - result["TSS"]).abs()

    # Join ATAC signal: max ATAC signal overlapping each enhancer
    atac = atac_df[["Chromosome", "Start", "End", "signalValue"]].copy()
    atac = atac.rename(columns={"signalValue": "atac_signal"})

    enh_coords = h3k[["Chromosome", "Start", "End", "enh_id"]].copy()
    atac_overlaps = bioframe.overlap(
        enh_coords,
        atac,
        cols1=("Chromosome", "Start", "End"),
        cols2=("Chromosome", "Start", "End"),
        suffixes=("", "_atac"),
        how="left",
    )
    # After left overlap, ATAC signal is in "atac_signal_atac"
    atac_signal_col = "atac_signal_atac" if "atac_signal_atac" in atac_overlaps.columns else "atac_signal"
    if atac_signal_col in atac_overlaps.columns:
        atac_per_enh = (
            atac_overlaps.groupby("enh_id")[atac_signal_col].max().rename("atac_signal")
        )
        result = result.merge(atac_per_enh, on="enh_id", how="left")
    else:
        result["atac_signal"] = 0.0

    result["atac_signal"] = result["atac_signal"].fillna(0.0)

    keep = [c for c in [
        "gene_id", "gene_name", "Chromosome", "Strand", "TSS",
        "enh_id", "enh_start", "enh_end", "enh_mid",
        "h3k27ac_signal", "atac_signal", "distance_to_tss",
    ] if c in result.columns]
    result = result[keep].drop_duplicates(subset=["gene_id", "enh_id"]).reset_index(drop=True)

    print(
        f"Enhancer-gene map: {len(result):,} pairs | "
        f"{result['gene_id'].nunique():,} genes | "
        f"{result['enh_id'].nunique():,} enhancers"
    )
    return result


def attach_exon_ids(
    enhancer_gene_map: pd.DataFrame,
    exon_annotations: pd.DataFrame,
) -> pd.DataFrame:
    exon_ids = exon_annotations[["exon_id", "gene_id"]].drop_duplicates()
    merged = enhancer_gene_map.merge(exon_ids, on="gene_id", how="inner")
    print(
        f"Exon-enhancer pairs: {len(merged):,} | "
        f"{merged['exon_id'].nunique():,} exons | "
        f"{merged['gene_id'].nunique():,} genes"
    )
    return merged


def build_enhancer_exon_map(
    tss_df: pd.DataFrame,
    exon_annotations: pd.DataFrame,
    h3k27ac_df: pd.DataFrame,
    atac_df: pd.DataFrame,
    window_kb: int = 500,
    output_path: str | None = None,
) -> pd.DataFrame:
    gene_map  = map_enhancers_to_genes(tss_df, h3k27ac_df, atac_df, window_kb)
    exon_map  = attach_exon_ids(gene_map, exon_annotations)
    if output_path is not None:
        save_parquet(exon_map, output_path)
    return exon_map
