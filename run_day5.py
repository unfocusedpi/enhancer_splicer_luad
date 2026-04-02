"""Run Day 5: gene-holdout cross-validation + permutation tests."""
import sys
sys.path.insert(0, ".")

import json
from pathlib import Path

from src.utils.io import load_config, load_parquet
from src.models.validation import run_day5_validation

cfg = load_config("config.yaml")

# --- Load feature matrix ---
print("=== Loading feature matrix ===")
feature_matrix = load_parquet(cfg["output"]["feature_matrix"])
print(f"Shape: {feature_matrix.shape}")
print(f"mean_psi non-null: {feature_matrix['mean_psi'].notna().sum():,}")
print(f"Unique genes with PSI: {feature_matrix.dropna(subset=['mean_psi'])['gene_name'].nunique():,}")

# --- Run gene-holdout validation ---
results = run_day5_validation(feature_matrix)

# --- Update model_metrics.json ---
metrics_path = Path(cfg["output"].get("model_metrics", "data/processed/model_metrics.json"))
existing = {}
if metrics_path.exists():
    with open(metrics_path) as f:
        existing = json.load(f)

existing["gene_holdout"] = {
    "model_a": results["cv_a"],
    "model_b": results["cv_b"],
    "model_c": results["cv_c"],
}
existing["permutation_test"] = results["permutation_c"]
existing["delta_gene_holdout_C_vs_A"] = (
    results["cv_c"]["cv_r2_mean"] - results["cv_a"]["cv_r2_mean"]
)

with open(metrics_path, "w") as f:
    json.dump(existing, f, indent=2)

print(f"\nMetrics saved: {metrics_path}")
print("\nDay 5 done.")
