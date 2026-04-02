"""Gradient-boosting model for PSI prediction (Model C).

Uses sklearn HistGradientBoostingRegressor which:
  - Handles NaN natively (no fillna needed for missing enhancer columns)
  - Is histogram-based (LightGBM-style) — fast on large datasets
  - Captures non-linear enhancer–PSI interactions missed by Ridge

Comparison pipeline: Ridge-A  vs  Ridge-B  vs  HGBR-C
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from src.models.baseline import (
    FEATURES_A,
    FEATURES_B,
    prepare_dataset,
    train_evaluate,
)

# ── HGBR-specific dataset prep ────────────────────────────────────────────────

def prepare_dataset_hgbr(feature_matrix: pd.DataFrame) -> pd.DataFrame:
    """Filter to labelled exons; keep NaN for enhancer cols (HGBR handles them).

    HGBR treats NaN as a distinct category, which correctly encodes
    'no enhancer linked to this exon'.
    """
    df = feature_matrix.dropna(subset=["mean_psi"]).copy()
    print(f"HGBR working dataset: {len(df):,} labelled exons")
    return df


# ── HGBR training & evaluation ────────────────────────────────────────────────

def train_hgbr(
    df: pd.DataFrame,
    feature_cols: list[str],
    name: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Train HistGradientBoostingRegressor and return metrics.

    Returns:
        (model, metrics_dict, (X_test, y_test, y_pred))
    """
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].values
    y = df["mean_psi"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2        = float(r2_score(y_test, y_pred))
    rmse      = float(mean_squared_error(y_test, y_pred) ** 0.5)
    pearson_r = float(np.corrcoef(y_test, y_pred)[0, 1])

    metrics = {
        "name":      name,
        "algorithm": "HistGradientBoosting",
        "features":  available,
        "n_train":   int(len(X_train)),
        "n_test":    int(len(X_test)),
        "R2":        r2,
        "RMSE":      rmse,
        "Pearson_r": pearson_r,
    }
    return model, metrics, (X_test, y_test, y_pred)


# ── Cross-validation ──────────────────────────────────────────────────────────

def cross_validate_model(
    model,
    df: pd.DataFrame,
    feature_cols: list[str],
    name: str,
    cv: int = 5,
    shuffle: bool = True,
) -> dict:
    """5-fold cross-validated R² for any unfitted sklearn estimator.

    shuffle=True  : random splits (leaky if gene-level labels, but shows
                    within-gene generalisation)
    shuffle=False : sequential splits (approximate chromosome-level holdout —
                    biologically honest; exposed to different gene sets per fold)
    """
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].values
    y = df["mean_psi"].values

    kf = KFold(n_splits=cv, shuffle=shuffle, random_state=42 if shuffle else None)
    scores = cross_val_score(model, X, y, cv=kf, scoring="r2", n_jobs=1)
    return {
        "name":         name,
        "shuffle":      shuffle,
        "cv_r2_mean":   float(scores.mean()),
        "cv_r2_std":    float(scores.std()),
        "cv_r2_scores": scores.tolist(),
    }


# ── Full Day-4 comparison pipeline ───────────────────────────────────────────

def run_day4_comparison(feature_matrix: pd.DataFrame) -> dict:
    """Train Models A (Ridge), B (Ridge), C (HGBR) and compare with 5-fold CV.

    Returns a dict with keys:
        metrics_a, metrics_b, metrics_c,
        cv_a, cv_b, cv_c,
        permutation_importance_c,
        test_data_a/b/c
    """
    # ── Datasets ──
    df_ridge = prepare_dataset(feature_matrix)       # fillna 0 for Ridge
    df_hgbr  = prepare_dataset_hgbr(feature_matrix)  # NaN kept for HGBR

    # ── Train ──
    print("\n--- Training Model A (Ridge, exon_length) ---")
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    model_a, metrics_a, td_a = train_evaluate(df_ridge, FEATURES_A, "Model A (Ridge, exon only)")

    print("--- Training Model B (Ridge, exon + enhancer) ---")
    model_b, metrics_b, td_b = train_evaluate(df_ridge, FEATURES_B, "Model B (Ridge, exon+enh)")

    print("--- Training Model C (HGBR, exon + enhancer) ---")
    model_c, metrics_c, (X_tc, y_tc, y_pc) = train_hgbr(
        df_hgbr, FEATURES_B, "Model C (HGBR, exon+enh)"
    )

    # ── 5-fold CV ──
    # Two CV strategies:
    #   shuffle=True  → random splits (leaky: same gene in train+val) — matches test R²
    #   shuffle=False → sequential splits (chromosome-level holdout) — biologically honest
    print("\n--- 5-fold cross-validation (shuffled, random splits) ---")
    ridge_a_est = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    ridge_b_est = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    hgbr_est_sh = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, random_state=42,
    )
    hgbr_est_seq = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=20, random_state=42,
    )

    cv_a   = cross_validate_model(ridge_a_est,  df_ridge, FEATURES_A, "Model A CV", shuffle=True)
    cv_b   = cross_validate_model(ridge_b_est,  df_ridge, FEATURES_B, "Model B CV", shuffle=True)
    cv_c   = cross_validate_model(hgbr_est_sh,  df_hgbr,  FEATURES_B, "Model C CV (shuffled)", shuffle=True)

    print("--- 5-fold CV (sequential / chromosome-level holdout) ---")
    cv_c_seq = cross_validate_model(hgbr_est_seq, df_hgbr, FEATURES_B, "Model C CV (sequential)", shuffle=False)

    # ── Comparison table ──
    comp_rows = [
        {**{k: v for k, v in metrics_a.items() if k != "features"},
         "CV_R2": cv_a["cv_r2_mean"], "CV_std": cv_a["cv_r2_std"]},
        {**{k: v for k, v in metrics_b.items() if k != "features"},
         "CV_R2": cv_b["cv_r2_mean"], "CV_std": cv_b["cv_r2_std"]},
        {**{k: v for k, v in metrics_c.items() if k != "features" and k != "algorithm"},
         "CV_R2": cv_c["cv_r2_mean"], "CV_std": cv_c["cv_r2_std"]},
    ]
    comp = pd.DataFrame(comp_rows).set_index("name")
    print("\n=== Day 4 Model Comparison ===")
    print(comp[["R2", "RMSE", "Pearson_r", "CV_R2", "CV_std"]].round(4).to_string())
    print(f"\nModel C chromosome-holdout CV R2: {cv_c_seq['cv_r2_mean']:.4f} +/- {cv_c_seq['cv_r2_std']:.4f}")
    print("(Negative chromosome CV = model does not generalise across chromosomes;")
    print(" reflects gene-level label leakage in random splits)")

    delta_bc = metrics_c["R2"] - metrics_b["R2"]
    delta_ac = metrics_c["R2"] - metrics_a["R2"]
    print(f"\nDelta R2 (C vs B): {delta_bc:+.4f}")
    print(f"Delta R2 (C vs A): {delta_ac:+.4f}")
    verdict = "YES" if metrics_c["R2"] > metrics_b["R2"] else "NO"
    print(f"HGBR captures non-linear signal: {verdict}")

    # ── Permutation importance for Model C ──
    feat_available = [c for c in FEATURES_B if c in df_hgbr.columns]
    result = permutation_importance(
        model_c, X_tc, y_tc, n_repeats=10, random_state=42, scoring="r2"
    )
    imp_c = pd.DataFrame({
        "feature":         feat_available,
        "importance_mean": result.importances_mean,
        "importance_std":  result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    print("\nModel C feature importances (permutation R2 drop):")
    print(imp_c.to_string(index=False))

    return {
        "model_a": model_a, "metrics_a": metrics_a, "cv_a": cv_a, "test_data_a": td_a,
        "model_b": model_b, "metrics_b": metrics_b, "cv_b": cv_b, "test_data_b": td_b,
        "model_c": model_c, "metrics_c": metrics_c, "cv_c": cv_c, "cv_c_seq": cv_c_seq,
        "test_data_c": (X_tc, y_tc, y_pc),
        "permutation_importance_c": imp_c,
    }
