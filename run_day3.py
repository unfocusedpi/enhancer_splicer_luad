"""Run Day 3: train baseline models and compare R²."""
import sys
sys.path.insert(0, ".")

import json
from pathlib import Path

from src.utils.io import load_config, load_parquet
from src.models.baseline import run_comparison

cfg = load_config("config.yaml")

# --- Load feature matrix ---
print("=== Loading feature matrix ===")
feature_matrix = load_parquet(cfg["output"]["feature_matrix"])
print(f"Shape: {feature_matrix.shape}")
print(f"mean_psi non-null: {feature_matrix['mean_psi'].notna().sum():,}")

# --- Train and compare models ---
print("\n=== Day 3: Model Training & Comparison ===")
results = run_comparison(feature_matrix)

# --- Save metrics as JSON ---
metrics_path = Path(cfg["output"].get("model_metrics", "data/processed/model_metrics.json"))
metrics_path.parent.mkdir(parents=True, exist_ok=True)

serialisable = {
    "model_a": {k: v for k, v in results["metrics_a"].items() if k != "features"},
    "model_b": {k: v for k, v in results["metrics_b"].items() if k != "features"},
    "delta_R2": results["metrics_b"]["R2"] - results["metrics_a"]["R2"],
    "permutation_importance": results["permutation_importance"][
        ["feature", "importance_mean", "importance_std"]
    ].to_dict(orient="records"),
}
with open(metrics_path, "w") as f:
    json.dump(serialisable, f, indent=2)

print(f"\nMetrics saved: {metrics_path}")
print("\nDay 3 done.")
