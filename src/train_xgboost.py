"""
Day 7 — XGBoost Model for DTI Prediction
"""

import pandas as pd
import numpy as np
import xgboost as xgb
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

# ── 3. Train/test split (random split) ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train size: {X_train.shape[0]} pairs")
print(f"Test size:  {X_test.shape[0]} pairs")

# ── 4. Train XGBoost ──────────────────────────────────────────────────────────
print("\nTraining XGBoost...")
model = xgb.XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    random_state=42,
    tree_method="hist",
    early_stopping_rounds=30,
    eval_metric="rmse",
    verbosity=1,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50
)
print("Training complete!")

# ── 5. Evaluate ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f"\n── XGBoost Results ───────────────────")
print(f"RMSE: {rmse:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"R²:   {r2:.4f}")

# ── 6. Compare with baseline ──────────────────────────────────────────────────
baseline = pd.read_csv("results/baseline_metrics.csv")
print(f"\n── Comparison ────────────────────────")
print(f"{'Model':<20} {'RMSE':<10} {'R²':<10}")
print(f"{'RandomForest':<20} {baseline['RMSE'].values[0]:<10.4f} {baseline['R2'].values[0]:<10.4f}")
print(f"{'XGBoost':<20} {rmse:<10.4f} {r2:<10.4f}")

# ── 7. Plot predicted vs actual ────────────────────────────────────────────────
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.3, color="darkorange", s=10)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r--", linewidth=1.5)
plt.xlabel("Actual pKd")
plt.ylabel("Predicted pKd")
plt.title(f"XGBoost — Predicted vs Actual\nRMSE={rmse:.3f}, R²={r2:.3f}")
plt.tight_layout()
plt.savefig("results/xgb_predicted_vs_actual.png", dpi=150)
plt.close()
print("\nSaved: results/xgb_predicted_vs_actual.png")

# ── 8. Plot training curve ────────────────────────────────────────────────────
results_dict = model.evals_result()
plt.figure(figsize=(8, 4))
plt.plot(results_dict["validation_0"]["rmse"], color="darkorange")
plt.xlabel("Boosting Round")
plt.ylabel("RMSE")
plt.title("XGBoost Training Curve")
plt.tight_layout()
plt.savefig("results/xgb_training_curve.png", dpi=150)
plt.close()
print("Saved: results/xgb_training_curve.png")

# ── 9. Save model ─────────────────────────────────────────────────────────────
joblib.dump(model, "results/models/xgb_model.joblib")
print("Saved: results/models/xgb_model.joblib")

# ── 10. Save XGBoost metrics ──────────────────────────────────────────────────
xgb_metrics = {"model": "XGBoost", "RMSE": rmse, "MSE": mse, "R2": r2}
pd.DataFrame([xgb_metrics]).to_csv("results/xgb_metrics.csv", index=False)
print("Saved: results/xgb_metrics.csv")

print("\nDay 7 complete!")