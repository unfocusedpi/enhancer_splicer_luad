"""Load and clean TCGASpliceSeq PSI data for LUAD.

TCGASpliceSeq (MD Anderson) provides precomputed PSI values for TCGA samples.
Download the LUAD PSI table from:
  https://bioinformatics.mdanderson.org/TCGASpliceSeq
  Select: Cancer = LUAD, then export / download as a tab-delimited file.
Place the file at:  data/raw/tcga/LUAD_PSI.txt

Column layout of the raw file:
  gene_name | exon_id | event_type | TCGA-XX-XXXX-01 | TCGA-XX-XXXX-01 | ...
PSI values range 0–100 (percentage); missing = '.' or empty.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import save_parquet


def load_psi(path: str | Path) -> pd.DataFrame:
    """Parse the TCGASpliceSeq PSI TSV file.

    Returns a DataFrame:
        index : MultiIndex(gene_name, exon_id, event_type)
        columns : TCGA sample barcodes (str)
        values : PSI as float in [0, 1], NaN where coverage was insufficient
    """
    path = Path(path)
    df = pd.read_csv(
        path,
        sep="\t",
        na_values=[".", "", "NA", "N/A"],
        low_memory=False,
    )

    # Identify metadata columns vs sample columns
    # TCGASpliceSeq v2: sample barcodes use underscores (TCGA_XX_XXXX)
    # TCGASpliceSeq v1: sample barcodes use hyphens  (TCGA-XX-XXXX)
    meta_cols = []
    sample_cols = []
    for col in df.columns:
        col_up = col.upper()
        if col_up.startswith("TCGA-") or col_up.startswith("TCGA_"):
            sample_cols.append(col)
        else:
            meta_cols.append(col)

    if len(meta_cols) < 1 or len(sample_cols) == 0:
        raise ValueError(
            f"Unexpected column layout in {path}. "
            f"Found {len(meta_cols)} meta cols and {len(sample_cols)} sample cols. "
            "Verify the file was downloaded correctly."
        )

    # TCGASpliceSeq includes clinical metadata rows at the top of the file
    # (Gender, Age, Height, etc.); drop them — they have empty as_id / exon columns.
    # PSI rows have a non-empty as_id (splice event ID).
    id_col_candidates = ["as_id", "exon_id", "exon", "as_event"]
    id_col = next((c for c in df.columns if c.lower() in id_col_candidates), None)
    if id_col is not None:
        df = df[df[id_col].notna() & (df[id_col].astype(str).str.strip() != "")]

    # Normalise metadata column names to lowercase
    col_map = {c: c.lower().strip() for c in meta_cols}
    df = df.rename(columns=col_map)

    # Build a consistent event ID from whatever identifier columns are present
    # TCGASpliceSeq v2 columns: symbol, as_id, splice_type, exons, ...
    # TCGASpliceSeq v1 columns: gene, exon_id, event_type, ...
    _id_priority = ["symbol", "gene_name", "gene",
                    "as_id", "exon_id", "exon",
                    "splice_type", "event_type", "type"]
    id_cols = [c for c in df.columns if c in _id_priority]
    if len(id_cols) >= 2:
        df["event_id"] = df[id_cols[:3]].astype(str).agg("|".join, axis=1)
    elif len(id_cols) == 1:
        df["event_id"] = df[id_cols[0]].astype(str)
    else:
        # Fallback: use integer index
        df["event_id"] = df.index.astype(str)

    df = df.set_index("event_id")

    # Keep only sample columns; convert PSI to [0,1] float
    psi = df[sample_cols].copy()
    psi = psi.apply(pd.to_numeric, errors="coerce")

    # TCGASpliceSeq stores values as 0–100; normalise to 0–1
    if psi.max().max() > 1.5:
        psi = psi / 100.0

    psi = psi.clip(0, 1)
    return psi


def filter_high_coverage_events(psi: pd.DataFrame, min_samples: int = 50) -> pd.DataFrame:
    """Keep only splice events measured in at least *min_samples* samples.

    Drops rows (events) where fewer than min_samples columns have a non-NaN PSI value.
    """
    valid_counts = psi.notna().sum(axis=1)
    mask = valid_counts >= min_samples
    filtered = psi.loc[mask]
    print(
        f"Coverage filter: kept {mask.sum():,} / {len(psi):,} events "
        f"(>={min_samples} samples with PSI)"
    )
    return filtered


def compute_mean_psi(psi: pd.DataFrame) -> pd.Series:
    """Per-event mean PSI across all samples (ignoring NaN)."""
    return psi.mean(axis=1)


def save_psi_matrix(psi: pd.DataFrame, output_path: str | Path) -> None:
    save_parquet(psi, output_path)


def align_psi_to_exons(
    psi: pd.DataFrame,
    exon_features: pd.DataFrame,
) -> pd.Series:
    """Level-1 PSI alignment: gene-symbol join.

    TCGASpliceSeq event IDs use the format ``SYMBOL|AS_ID|SPLICE_TYPE``.
    Gencode exon IDs (``ENSE000...``) cannot be directly joined, but both
    tables share gene symbols.  This function aggregates PSI to gene level
    and maps each exon to its gene's mean PSI.

    Steps:
      1. Compute per-event mean PSI across all samples.
      2. Parse the SYMBOL prefix from each event_id (split on ``|``).
      3. Aggregate to gene level: ``gene_mean_psi = groupby(symbol).mean()``.
      4. Map back to exons via ``exon_features["gene_name"]``.

    Args:
        psi           : PSI matrix indexed by event_id (events × samples).
        exon_features : DataFrame indexed by exon_id with a ``gene_name`` column.

    Returns:
        pd.Series indexed by exon_id with mean_psi values.
        Exons in genes not covered by TCGASpliceSeq will have NaN.
    """
    # Step 1: per-event mean PSI
    event_mean = psi.mean(axis=1)

    # Step 2: extract gene symbol from event_id (SYMBOL|AS_ID|SPLICE_TYPE)
    symbol = event_mean.index.str.split("|").str[0].str.strip().str.upper()

    # Step 3: gene-level mean PSI (average over all splice events for the gene)
    gene_mean = (
        pd.Series(event_mean.values, index=symbol, name="mean_psi")
        .groupby(level=0)
        .mean()
    )

    n_genes_psi = len(gene_mean)

    # Step 4: map to exons via gene_name
    gene_name_upper = exon_features["gene_name"].str.upper()
    psi_per_exon = gene_name_upper.map(gene_mean)
    psi_per_exon.name = "mean_psi"

    n_covered = psi_per_exon.notna().sum()
    print(
        f"PSI alignment (Level 1 — gene-symbol): "
        f"{n_genes_psi:,} genes in TCGASpliceSeq -> "
        f"{n_covered:,} / {len(psi_per_exon):,} exons labelled"
    )
    return psi_per_exon


def load_and_process_psi(
    raw_path: str | Path,
    min_samples: int = 50,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """End-to-end: load → filter → optionally save. Returns filtered PSI DataFrame."""
    psi = load_psi(raw_path)
    print(f"Loaded PSI matrix: {psi.shape[0]:,} events × {psi.shape[1]:,} samples")
    psi = filter_high_coverage_events(psi, min_samples=min_samples)
    if output_path is not None:
        save_psi_matrix(psi, output_path)
    return psi
