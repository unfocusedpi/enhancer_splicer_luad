"""Ridge regression baseline models for PSI prediction.

Model A: exon structural features only (exon_length).
Model B: exon + enhancer features (H3K27ac signal, ATAC score, distance).

The comparison quantifies how much enhancer activity signals improve PSI
prediction beyond the structural baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ── Feature sets ──────────────────────────────────────────────────────────────

FEATURES_A = ["exon_length"]

FEATURES_B = [
    "exon_length",
    "n_enhancers",
    "mean_h3k27ac",
    "max_h3k27ac",
    "mean_atac",
    "max_atac",
    "mean_distance",
    "min_distance",
]

_ENHANCER_COLS = [c for c in FEATURES_B if c != "exon_length"]


# ── Data preparation ──────────────────────────────────────────────────────────

def prepare_dataset(feature_matrix: pd.DataFrame) -> pd.DataFrame:
    """Filter to labelled exons and impute missing enhancer values with 0.

    Exons with no linked enhancers have NaN for all enhancer columns.
    Setting those to 0 means 'no signal' — the correct encoding for an exon
    with no nearby enhancers.
    """
    df = feature_matrix.dropna(subset=["mean_psi"]).copy()
    for col in _ENHANCER_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)
    print(f"Working dataset: {len(df):,} labelled exons")
    return df


# ── Training & evaluation ─────────────────────────────────────────────────────

def train_evaluate(
    df: pd.DataFrame,
    feature_cols: list[str],
    name: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Train a Ridge regression pipeline and return metrics.

    Returns:
        (model, metrics_dict, (X_test, y_test, y_pred))
    """
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].values
    y = df["mean_psi"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2   = r2_score(y_test, y_pred)
    rmse = float(mean_squared_error(y_test, y_pred) ** 0.5)
    pearson_r = float(np.corrcoef(y_test, y_pred)[0, 1])

    metrics = {
        "name":      name,
        "features":  available,
        "n_train":   int(len(X_train)),
        "n_test":    int(len(X_test)),
        "R2":        float(r2),
        "RMSE":      float(rmse),
        "Pearson_r": pearson_r,
    }
    return model, metrics, (X_test, y_test, y_pred)


# ── Permutation importance ────────────────────────────────────────────────────

def permutation_importance_analysis(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_cols: list[str],
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance (R² drop when a feature is shuffled)."""
    result = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="r2",
    )
    imp_df = pd.DataFrame({
        "feature":          feature_cols,
        "importance_mean":  result.importances_mean,
        "importance_std":   result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return imp_df


# ── Full comparison pipeline ──────────────────────────────────────────────────

def run_comparison(feature_matrix: pd.DataFrame) -> dict:
    """End-to-end: prepare → train A and B → compare → return results.

    Returns a dict with keys:
        model_a, model_b, metrics_a, metrics_b, permutation_importance
    """
    df = prepare_dataset(feature_matrix)

    print("\n--- Training Model A (exon_length only) ---")
    model_a, metrics_a, (X_test_a, y_test_a, y_pred_a) = train_evaluate(
        df, FEATURES_A, "Model A (exon only)"
    )

    print("--- Training Model B (exon + enhancer features) ---")
    model_b, metrics_b, (X_test_b, y_test_b, y_pred_b) = train_evaluate(
        df, FEATURES_B, "Model B (exon + enhancer)"
    )

    # Comparison table
    comp = pd.DataFrame([metrics_a, metrics_b]).set_index("name")
    print("\n=== Model Comparison ===")
    print(comp[["R2", "RMSE", "Pearson_r"]].round(4).to_string())

    delta_r2 = metrics_b["R2"] - metrics_a["R2"]
    verdict  = "YES -- enhancers add predictive signal" if delta_r2 > 0 else "NO"
    print(f"\nDelta R2 (B - A): {delta_r2:+.4f}")
    print(f"Enhancers improve PSI prediction: {verdict}")

    # Permutation importance for Model B
    feat_b_available = [c for c in FEATURES_B if c in df.columns]
    imp_df = permutation_importance_analysis(
        model_b, X_test_b, y_test_b, feat_b_available
    )
    print("\nFeature importances (Model B, permutation R2 drop):")
    print(imp_df.to_string(index=False))

    return {
        "model_a":               model_a,
        "model_b":               model_b,
        "metrics_a":             metrics_a,
        "metrics_b":             metrics_b,
        "permutation_importance": imp_df,
        "test_data_a":           (X_test_a, y_test_a, y_pred_a),
        "test_data_b":           (X_test_b, y_test_b, y_pred_b),
    }
