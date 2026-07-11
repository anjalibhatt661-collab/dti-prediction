"""
Day 9 — SHAP Interpretability for XGBoost DTI Model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap
from sklearn.model_selection import train_test_split
import os

os.makedirs("results", exist_ok=True)

# ── 1. Load data and model ─────────────────────────────────────────────────────
print("Loading data and model...")
df = pd.read_csv("data/processed/davis_features.csv")

drop_cols = ["Drug_ID", "Target_ID", "pKd"]
X = df.drop(columns=drop_cols)
y = df["pKd"].values
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X.values, y, test_size=0.2, random_state=42
)

model = joblib.load("results/models/xgb_model.joblib")
print("Model loaded.")

# ── 2. Compute SHAP values ────────────────────────────────────────────────────
print("\nComputing SHAP values (this may take 2-3 minutes)...")
explainer   = shap.TreeExplainer(model)

# Use a sample of 500 test points for speed
sample_idx  = np.random.RandomState(42).choice(len(X_test), size=500, replace=False)
X_sample    = X_test[sample_idx]
shap_values = explainer.shap_values(X_sample)

print(f"SHAP values shape: {shap_values.shape}")

# ── 3. Plot 1 — SHAP Summary Plot (global feature importance) ─────────────────
print("\nGenerating SHAP summary plot...")
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    max_display=20,
    show=False
)
plt.title("SHAP Summary Plot — Top 20 Features", fontsize=13)
plt.tight_layout()
plt.savefig("results/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: results/shap_summary.png")

# ── 4. Plot 2 — SHAP Bar Plot (mean absolute SHAP values) ─────────────────────
print("Generating SHAP bar plot...")
mean_shap = np.abs(shap_values).mean(axis=0)
top20_idx  = np.argsort(mean_shap)[-20:][::-1]
top20_names = [feature_names[i] for i in top20_idx]
top20_vals  = mean_shap[top20_idx]

plt.figure(figsize=(10, 7))
plt.barh(range(20), top20_vals[::-1], color="darkorange")
plt.yticks(range(20), top20_names[::-1])
plt.xlabel("Mean |SHAP value|")
plt.title("Top 20 Most Important Features\n(Mean Absolute SHAP Value)")
plt.tight_layout()
plt.savefig("results/shap_bar.png", dpi=150)
plt.close()
print("Saved: results/shap_bar.png")

# ── 5. Plot 3 — SHAP Force Plot for 3 individual predictions ──────────────────
print("Generating individual SHAP force plots...")
fig, axes = plt.subplots(3, 1, figsize=(14, 8))

for i, idx in enumerate([0, 1, 2]):
    ax = axes[i]
    sv   = shap_values[idx]
    base = explainer.expected_value
    pred = base + sv.sum()

    # Top 5 positive and negative contributors
    top_pos = np.argsort(sv)[-5:][::-1]
    top_neg = np.argsort(sv)[:5]
    top_idx = np.concatenate([top_pos, top_neg])
    top_sv  = sv[top_idx]
    top_nm  = [feature_names[j] for j in top_idx]

    colors = ["darkorange" if v > 0 else "steelblue" for v in top_sv]
    ax.barh(range(len(top_sv)), top_sv, color=colors)
    ax.set_yticks(range(len(top_sv)))
    ax.set_yticklabels(top_nm, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(
        f"Sample {idx+1} — Actual pKd: {y_test[sample_idx[idx]]:.2f}, "
        f"Predicted: {pred:.2f}",
        fontsize=9
    )
    ax.set_xlabel("SHAP value")

plt.suptitle("SHAP Explanation — 3 Individual Predictions", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("results/shap_individual.png", dpi=150)
plt.close()
print("Saved: results/shap_individual.png")

# ── 6. Print top 10 most important features ────────────────────────────────────
print(f"\n── Top 10 Most Important Features ───")
for i, (name, val) in enumerate(zip(top20_names[:10], top20_vals[:10])):
    ftype = "drug fingerprint" if name.startswith("fp_") else "protein feature"
    print(f"{i+1:>2}. {name:<20} SHAP={val:.4f}  ({ftype})")

print("\nDay 9 complete!")