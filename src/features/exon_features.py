"""Compute per-exon sequence and structural features.

Features:
  exon_length    — end - start (bp)
  gc_content     — G+C fraction
  donor_score    — MaxEntScan 5' splice site score (9-mer)
  acceptor_score — MaxEntScan 3' splice site score (23-mer)

Requires an hg38 FASTA indexed with pyfaidx.
Uses our pure-Python MaxEntScan implementation (src/utils/maxent.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.genome_loader import get_sequence
from src.utils.io import save_parquet
from src.utils import maxent


def compute_exon_length(exon_df: pd.DataFrame) -> pd.Series:
    return (exon_df["End"] - exon_df["Start"]).rename("exon_length")


def compute_gc_content(exon_df: pd.DataFrame, fasta_path: str | Path) -> pd.Series:
    gc_values = []
    for _, row in tqdm(exon_df.iterrows(), total=len(exon_df), desc="GC content"):
        seq = get_sequence(fasta_path, row["Chromosome"], int(row["Start"]), int(row["End"]), row["Strand"])
        gc = (seq.count("G") + seq.count("C")) / len(seq) if seq else np.nan
        gc_values.append(gc)
    return pd.Series(gc_values, index=exon_df.index, name="gc_content")


def _donor_seq(fasta_path, chrom, start, end, strand) -> str:
    """9-mer: 3 exonic nt + 6 intronic nt at the 5' splice site."""
    if strand == "+":
        return get_sequence(fasta_path, chrom, end - 3, end + 6, "+")
    else:
        return get_sequence(fasta_path, chrom, start - 6, start + 3, "-")


def _acceptor_seq(fasta_path, chrom, start, end, strand) -> str:
    """23-mer: 20 intronic nt + 3 exonic nt at the 3' splice site."""
    if strand == "+":
        return get_sequence(fasta_path, chrom, max(0, start - 20), start + 3, "+")
    else:
        return get_sequence(fasta_path, chrom, end - 3, end + 20, "-")


def compute_splice_site_scores(exon_df: pd.DataFrame, fasta_path: str | Path) -> pd.DataFrame:
    donor_scores, acceptor_scores = [], []

    for _, row in tqdm(exon_df.iterrows(), total=len(exon_df), desc="Splice site scores"):
        chrom  = row["Chromosome"]
        start  = int(row["Start"])
        end    = int(row["End"])
        strand = row["Strand"]

        try:
            seq9 = _donor_seq(fasta_path, chrom, start, end, strand)
            d_score = maxent.score5(seq9) if len(seq9) == 9 else np.nan
        except Exception:
            d_score = np.nan

        try:
            seq23 = _acceptor_seq(fasta_path, chrom, start, end, strand)
            a_score = maxent.score3(seq23) if len(seq23) == 23 else np.nan
        except Exception:
            a_score = np.nan

        donor_scores.append(d_score)
        acceptor_scores.append(a_score)

    return pd.DataFrame(
        {"donor_score": donor_scores, "acceptor_score": acceptor_scores},
        index=exon_df.index,
    )


def build_exon_feature_table(
    exon_df: pd.DataFrame,
    fasta_path: str | Path,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    features = exon_df[["exon_id", "gene_id", "gene_name", "Chromosome", "Start", "End", "Strand"]].copy()
    features = features.set_index("exon_id")

    print("Computing exon lengths ...")
    features["exon_length"] = compute_exon_length(features)

    print("Computing GC content ...")
    features["gc_content"] = compute_gc_content(features, fasta_path)

    print("Computing splice site scores ...")
    ss = compute_splice_site_scores(features.reset_index(), fasta_path)
    ss.index = features.index
    features = pd.concat([features, ss], axis=1)

    n_ok = features[["exon_length", "gc_content", "donor_score", "acceptor_score"]].notna().all(axis=1).sum()
    print(f"Feature table: {len(features):,} exons | {n_ok:,} fully complete")

    if output_path is not None:
        save_parquet(features, output_path)

    return features
