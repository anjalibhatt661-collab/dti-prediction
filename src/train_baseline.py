"""
Day 6 — Baseline Random Forest Model
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib
import os

os.makedirs("results", exist_ok=True)
os.makedirs("results/models", exist_ok=True)

# ── 1. Load features ───────────────────────────────────────────────────────────
print("Loading feature table...")
df = pd.read_csv("data/processed/davis_features.csv")
print(f"Shape: {df.shape}")

# ── 2. Define X and y ─────────────────────────────────────────────────────────
drop_cols = ["Drug_ID", "Target_ID", "pKd"]
X = df.drop(columns=drop_cols).values
y = df["pKd"].values

print(f"Features (X): {X.shape}")
print(f"Labels   (y): {y.shape}")

# ── 3. Train/test split ────────────────────────────────────────────────────────
# stratify by drug to avoid same drug in train and test
unique_drugs = df["Drug_ID"].unique()
train_drugs, test_drugs = train_test_split(
    unique_drugs, test_size=0.2, random_state=42
)

train_mask = df["Drug_ID"].isin(train_drugs)
test_mask  = df["Drug_ID"].isin(test_drugs)

X_train, y_train = X[train_mask], y[train_mask]
X_test,  y_test  = X[test_mask],  y[test_mask]

print(f"\nTrain size: {X_train.shape[0]} pairs")
print(f"Test size:  {X_test.shape[0]} pairs")

# ── 4. Train Random Forest baseline ───────────────────────────────────────────
print("\nTraining Random Forest baseline...")
rf = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
print("Training complete!")

# ── 5. Evaluate ────────────────────────────────────────────────────────────────
y_pred = rf.predict(X_test)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f"\n── Baseline Results ──────────────────")
print(f"RMSE: {rmse:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"R²:   {r2:.4f}")

# ── 6. Plot predicted vs actual ────────────────────────────────────────────────
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.3, color="steelblue", s=10)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r--", linewidth=1.5)
plt.xlabel("Actual pKd")
plt.ylabel("Predicted pKd")
plt.title(f"Random Forest — Predicted vs Actual\nRMSE={rmse:.3f}, R²={r2:.3f}")
plt.tight_layout()
plt.savefig("results/rf_predicted_vs_actual.png", dpi=150)
plt.close()
print("\nSaved: results/rf_predicted_vs_actual.png")

# ── 7. Save model ─────────────────────────────────────────────────────────────
joblib.dump(rf, "results/models/rf_baseline.joblib")
print("Saved: results/models/rf_baseline.joblib")

# ── 8. Save metrics for comparison ────────────────────────────────────────────
metrics = {"model": "RandomForest", "RMSE": rmse, "MSE": mse, "R2": r2}
pd.DataFrame([metrics]).to_csv("results/baseline_metrics.csv", index=False)
print("Saved: results/baseline_metrics.csv")

print("\nDay 6 complete!")