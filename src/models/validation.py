"""Day 5 validation: gene-holdout cross-validation + permutation tests.

The core problem with Days 3–4 evaluation:
  All exons of a gene share the SAME mean_psi label (gene-level average) AND
  the SAME enhancer features (same 500kb TSS window).  Random train/test splits
  therefore leak gene identity into the test set → inflated shuffled CV R².

Fix: GroupKFold(groups=gene_name) guarantees no gene appears in both train and
test.  This gives the biologically honest question:
  "Can enhancer signals predict PSI for genes the model has never seen?"

Permutation test: shuffle mean_h3k27ac in the training data, retrain, re-eval
on the held-out genes → if R² collapses to Model-A level, the enhancer signal
is real and not an artifact of gene-level structure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.baseline import FEATURES_A, FEATURES_B, prepare_dataset
from src.models.gradient_boost import prepare_dataset_hgbr

# ── Gene-holdout CV ───────────────────────────────────────────────────────────

def gene_holdout_cv(
    model,
    df: pd.DataFrame,
    feature_cols: list[str],
    name: str,
    n_splits: int = 5,
) -> dict:
    """GroupKFold cross-validation grouped by gene_name.

    No gene appears in both train and test within any fold.
    This directly eliminates gene-level label leakage.

    Args:
        model:        Unfitted sklearn estimator.
        df:           DataFrame with feature columns, mean_psi, gene_name.
        feature_cols: Feature columns to use (must be present in df).
        name:         Label for printing.
        n_splits:     Number of CV folds (default 5).

    Returns dict:
        name, cv_r2_mean, cv_r2_std, cv_r2_scores, n_genes, n_exons
    """
    available = [c for c in feature_cols if c in df.columns]
    X      = df[available].values
    y      = df["mean_psi"].values
    groups = df["gene_name"].values

    n_genes = len(np.unique(groups))
    gkf     = GroupKFold(n_splits=n_splits)
    scores  = cross_val_score(model, X, y, cv=gkf, groups=groups,
                              scoring="r2", n_jobs=1)

    print(f"  {name:42s}  gene-holdout CV R2 = {scores.mean():+.4f} +/- {scores.std():.4f}")
    return {
        "name":          name,
        "n_genes":       int(n_genes),
        "n_exons":       int(len(df)),
        "cv_r2_mean":    float(scores.mean()),
        "cv_r2_std":     float(scores.std()),
        "cv_r2_scores":  scores.tolist(),
    }


# ── Permutation sanity check ──────────────────────────────────────────────────

def permutation_sanity_check(
    model,
    df: pd.DataFrame,
    feature_cols: list[str],
    shuffle_col: str = "mean_h3k27ac",
    n_repeats: int = 5,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """Gene-holdout CV after shuffling one feature column in the TRAINING folds.

    For each fold:
      - Shuffle `shuffle_col` in the training set only (test set unchanged).
      - Train on shuffled features, predict on honest test set.
      - Record R² for that fold.

    If the column carries real signal, average R² will drop toward or below 0.

    Returns dict:
        shuffle_col, baseline_r2 (from gene_holdout_cv result),
        permuted_r2_mean, permuted_r2_std, permuted_r2_scores
    """
    rng       = np.random.default_rng(random_state)
    available = [c for c in feature_cols if c in df.columns]
    col_idx   = available.index(shuffle_col) if shuffle_col in available else None

    X      = df[available].values.copy()
    y      = df["mean_psi"].values
    groups = df["gene_name"].values

    gkf    = GroupKFold(n_splits=n_splits)
    scores = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train = X[train_idx].copy()
        X_test  = X[test_idx]
        y_train = y[train_idx]
        y_test  = y[test_idx]

        if col_idx is not None:
            for _ in range(n_repeats):
                X_train_perm = X_train.copy()
                X_train_perm[:, col_idx] = rng.permutation(X_train_perm[:, col_idx])

                import sklearn.base as _base
                m = _base.clone(model)
                m.fit(X_train_perm, y_train)
                y_pred = m.predict(X_test)
                scores.append(float(r2_score(y_test, y_pred)))

    perm_r2_mean = float(np.mean(scores))
    perm_r2_std  = float(np.std(scores))
    print(f"  Permutation ({shuffle_col} shuffled in train): "
          f"R2 = {perm_r2_mean:+.4f} +/- {perm_r2_std:.4f}")

    return {
        "shuffle_col":        shuffle_col,
        "permuted_r2_mean":   perm_r2_mean,
        "permuted_r2_std":    perm_r2_std,
        "permuted_r2_scores": scores,
    }


# ── Full Day-5 pipeline ───────────────────────────────────────────────────────

def run_day5_validation(feature_matrix: pd.DataFrame) -> dict:
    """End-to-end Day-5: gene-holdout CV for A/B/C + permutation test on C.

    Steps:
    1. Prepare dataset (fillna 0 for Ridge; NaN kept for HGBR).
    2. gene_holdout_cv for Model A (Ridge, exon_length).
    3. gene_holdout_cv for Model B (Ridge, exon + enhancer).
    4. gene_holdout_cv for Model C (HGBR, exon + enhancer).
    5. permutation_sanity_check for Model C (shuffle mean_h3k27ac in train).
    6. Print comparison table and interpretation.
    7. Return results dict.
    """
    df_ridge = prepare_dataset(feature_matrix)    # fillna 0
    df_hgbr  = prepare_dataset_hgbr(feature_matrix)  # NaN kept

    # gene_name must be present (it is in feature_matrix via exon_features)
    for df, tag in [(df_ridge, "ridge"), (df_hgbr, "hgbr")]:
        if "gene_name" not in df.columns:
            raise ValueError(f"gene_name missing from {tag} dataset — "
                             "feature_matrix must include gene_name column.")

    ridge_a = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=1.0))])
    ridge_b = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=1.0))])
    hgbr_c  = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, random_state=42,
    )
    hgbr_c_perm = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, random_state=42,
    )

    print("\n=== Gene-holdout cross-validation ===")
    cv_a = gene_holdout_cv(ridge_a, df_ridge, FEATURES_A, "Model A (Ridge, exon only)")
    cv_b = gene_holdout_cv(ridge_b, df_ridge, FEATURES_B, "Model B (Ridge, exon+enh)")
    cv_c = gene_holdout_cv(hgbr_c,  df_hgbr,  FEATURES_B, "Model C (HGBR,  exon+enh)")

    print("\n=== Permutation test (Model C, shuffle mean_h3k27ac in train) ===")
    perm_c = permutation_sanity_check(
        hgbr_c_perm, df_hgbr, FEATURES_B,
        shuffle_col="mean_h3k27ac",
        n_repeats=3, n_splits=5,
    )

    # ── Summary table ──
    comp = pd.DataFrame([
        {"Model": "A (Ridge, exon only)", "Gene-holdout R2": cv_a["cv_r2_mean"],
         "std": cv_a["cv_r2_std"]},
        {"Model": "B (Ridge, exon+enh)",  "Gene-holdout R2": cv_b["cv_r2_mean"],
         "std": cv_b["cv_r2_std"]},
        {"Model": "C (HGBR,  exon+enh)", "Gene-holdout R2": cv_c["cv_r2_mean"],
         "std": cv_c["cv_r2_std"]},
    ]).set_index("Model")
    print("\n=== Day 5 Summary ===")
    print(comp.round(4).to_string())

    delta_ca = cv_c["cv_r2_mean"] - cv_a["cv_r2_mean"]
    delta_cb = cv_c["cv_r2_mean"] - cv_b["cv_r2_mean"]
    perm_drop = cv_c["cv_r2_mean"] - perm_c["permuted_r2_mean"]
    print(f"\nDelta gene-holdout R2 (C vs A): {delta_ca:+.4f}")
    print(f"Delta gene-holdout R2 (C vs B): {delta_cb:+.4f}")
    print(f"R2 drop after permuting mean_h3k27ac: {perm_drop:+.4f}")

    hyp = "SUPPORTED" if cv_c["cv_r2_mean"] > cv_a["cv_r2_mean"] else "NOT supported"
    perm_ok = "CONFIRMED" if perm_drop > 0.001 else "weak"
    print(f"\nHypothesis (enhancers > exon-only on unseen genes): {hyp}")
    print(f"Permutation signal check: {perm_ok}")

    return {
        "cv_a": cv_a,
        "cv_b": cv_b,
        "cv_c": cv_c,
        "permutation_c": perm_c,
    }
