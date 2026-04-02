"""Run Day 4: Gradient Boosting model + 5-fold cross-validation."""
import sys
sys.path.insert(0, ".")

import json
from pathlib import Path

from src.utils.io import load_config, load_parquet
from src.models.gradient_boost import run_day4_comparison

cfg = load_config("config.yaml")

# --- Load feature matrix ---
print("=== Loading feature matrix ===")
feature_matrix = load_parquet(cfg["output"]["feature_matrix"])
print(f"Shape: {feature_matrix.shape}")
print(f"mean_psi non-null: {feature_matrix['mean_psi'].notna().sum():,}")

# --- Train all three models + CV ---
print("\n=== Day 4: Advanced Model Training ===")
results = run_day4_comparison(feature_matrix)

# --- Update model_metrics.json ---
metrics_path = Path(cfg["output"].get("model_metrics", "data/processed/model_metrics.json"))

existing = {}
if metrics_path.exists():
    with open(metrics_path) as f:
        existing = json.load(f)

existing["model_c"] = {
    k: v for k, v in results["metrics_c"].items()
    if k not in ("features", "algorithm")
}
existing["cv"] = {
    "model_a": results["cv_a"],
    "model_b": results["cv_b"],
    "model_c_shuffled":    results["cv_c"],
    "model_c_sequential":  results["cv_c_seq"],
}
existing["delta_R2_C_vs_B"] = results["metrics_c"]["R2"] - results["metrics_b"]["R2"]
existing["delta_R2_C_vs_A"] = results["metrics_c"]["R2"] - results["metrics_a"]["R2"]
existing["permutation_importance_c"] = results["permutation_importance_c"][
    ["feature", "importance_mean", "importance_std"]
].to_dict(orient="records")

with open(metrics_path, "w") as f:
    json.dump(existing, f, indent=2)

print(f"\nMetrics saved: {metrics_path}")
print("\nDay 4 done.")
