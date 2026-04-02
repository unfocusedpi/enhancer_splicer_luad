"""Aggregate per-enhancer signals into per-exon summary features.

Takes the long enhancer-exon map (one row per exon-enhancer pair) and
collapses it to one row per exon by aggregating over all linked enhancers.

Resulting per-exon enhancer features:
  n_enhancers          : number of linked enhancers
  mean_h3k27ac         : mean H3K27ac signal across linked enhancers
  max_h3k27ac          : max H3K27ac signal
  mean_atac            : mean ATAC signal (0 if no ATAC overlap)
  max_atac             : max ATAC signal
  mean_distance        : mean distance (bp) from enhancer midpoint to TSS
  min_distance         : distance of the nearest enhancer
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import save_parquet


def aggregate_enhancer_features(
    enhancer_exon_map: pd.DataFrame,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Collapse the long enhancer-exon map to one row per exon.

    Input columns expected: exon_id, h3k27ac_signal, atac_signal, distance_to_tss.
    Returns a DataFrame indexed by exon_id.
    """
    grp = enhancer_exon_map.groupby("exon_id")

    agg = pd.DataFrame({
        "n_enhancers":   grp["enh_id"].nunique(),
        "mean_h3k27ac":  grp["h3k27ac_signal"].mean(),
        "max_h3k27ac":   grp["h3k27ac_signal"].max(),
        "mean_atac":     grp["atac_signal"].mean(),
        "max_atac":      grp["atac_signal"].max(),
        "mean_distance": grp["distance_to_tss"].mean(),
        "min_distance":  grp["distance_to_tss"].min(),
    })

    print(
        f"Aggregated enhancer features: {len(agg):,} exons | "
        f"mean enhancers/exon: {agg['n_enhancers'].mean():.1f}"
    )

    if output_path is not None:
        save_parquet(agg, output_path)

    return agg


def merge_all_features(
    exon_features: pd.DataFrame,
    enhancer_agg: pd.DataFrame,
    psi_mean: pd.Series | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Join exon sequence features + aggregated enhancer features + mean PSI.

    Exons with no linked enhancers get NaN for all enhancer features
    (they are NOT dropped — the model comparison requires them as a baseline).

    Args:
        exon_features : DataFrame indexed by exon_id (from exon_features.py)
        enhancer_agg  : DataFrame indexed by exon_id (from aggregate_enhancer_features)
        psi_mean      : Series indexed by event_id (from tcga_loader.compute_mean_psi)
                        The event_id format from TCGASpliceSeq may differ from exon_id;
                        users should align these manually in the notebook.
        output_path   : If given, saves result as parquet.

    Returns:
        Combined DataFrame indexed by exon_id.
    """
    combined = exon_features.join(enhancer_agg, how="left")

    if psi_mean is not None:
        psi_mean = psi_mean.rename("mean_psi")
        combined = combined.join(psi_mean, how="left")

    n_with_enhancers = combined["n_enhancers"].notna().sum()
    n_with_psi = combined["mean_psi"].notna().sum() if "mean_psi" in combined.columns else None

    print(
        f"Feature matrix: {len(combined):,} exons | "
        f"{n_with_enhancers:,} with enhancer features"
        + (f" | {n_with_psi:,} with PSI labels" if n_with_psi is not None else "")
    )

    if output_path is not None:
        save_parquet(combined, output_path)

    return combined


def permutation_sanity_check(
    feature_matrix: pd.DataFrame,
    feature_col: str = "mean_h3k27ac",
    target_col: str = "mean_psi",
    n_permutations: int = 100,
    random_state: int = 42,
) -> dict:
    """Shuffle a feature column and recompute Pearson correlation with PSI.

    Validates that the observed correlation is not due to chance.
    Returns a dict with: observed_r, permuted_r_mean, permuted_r_std.
    """
    import numpy as np

    df = feature_matrix[[feature_col, target_col]].dropna()
    if len(df) < 10:
        raise ValueError("Too few complete rows for permutation check.")

    observed_r = df[feature_col].corr(df[target_col])

    rng = np.random.default_rng(random_state)
    perm_rs = []
    for _ in range(n_permutations):
        shuffled = rng.permutation(df[feature_col].values)
        r = pd.Series(shuffled).corr(df[target_col].reset_index(drop=True))
        perm_rs.append(r)

    result = {
        "observed_r": observed_r,
        "permuted_r_mean": float(np.mean(perm_rs)),
        "permuted_r_std": float(np.std(perm_rs)),
    }
    print(
        f"Permutation check ({feature_col} → {target_col}): "
        f"observed r={observed_r:.4f} | "
        f"permuted mean={result['permuted_r_mean']:.4f} ± {result['permuted_r_std']:.4f}"
    )
    return result
