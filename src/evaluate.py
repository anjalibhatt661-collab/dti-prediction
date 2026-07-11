"""
Day 8 — Model Evaluation and Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os

os.makedirs("results", exist_ok=True)

# ── 1. Load data and model ─────────────────────────────────────────────────────
print("Loading data and model...")
df = pd.read_csv("data/processed/davis_features.csv")

drop_cols = ["Drug_ID", "Target_ID", "pKd"]
X = df.drop(columns=drop_cols).values
y = df["pKd"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = joblib.load("results/models/xgb_model.joblib")
y_pred = model.predict(X_test)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f"XGBoost — RMSE: {rmse:.4f}, R²: {r2:.4f}")

# ── 2. Residuals ───────────────────────────────────────────────────────────────
residuals = y_test - y_pred

# ── 3. Four-panel evaluation figure ───────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(2, 2, figure=fig)

# Panel 1 — Predicted vs Actual
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test, y_pred, alpha=0.3, color="darkorange", s=10)
ax1.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r--", linewidth=1.5)
ax1.set_xlabel("Actual pKd")
ax1.set_ylabel("Predicted pKd")
ax1.set_title(f"Predicted vs Actual\nRMSE={rmse:.3f}, R²={r2:.3f}")

# Panel 2 — Residual distribution
ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(residuals, bins=60, color="steelblue", edgecolor="white")
ax2.axvline(0, color="red", linestyle="--", linewidth=1.5)
ax2.set_xlabel("Residual (Actual - Predicted)")
ax2.set_ylabel("Count")
ax2.set_title(f"Residual Distribution\nMean={residuals.mean():.3f}, Std={residuals.std():.3f}")

# Panel 3 — Residuals vs Predicted
ax3 = fig.add_subplot(gs[1, 0])
ax3.scatter(y_pred, residuals, alpha=0.3, color="purple", s=10)
ax3.axhline(0, color="red", linestyle="--", linewidth=1.5)
ax3.set_xlabel("Predicted pKd")
ax3.set_ylabel("Residual")
ax3.set_title("Residuals vs Predicted")

# Panel 4 — Error by pKd range
ax4 = fig.add_subplot(gs[1, 1])
bins  = [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 11.0]
labels = ["5.0-5.5", "5.5-6.0", "6.0-6.5", "6.5-7.0",
          "7.0-7.5", "7.5-8.0", "8.0+"]
df_test = pd.DataFrame({"actual": y_test, "pred": y_pred})
df_test["range"] = pd.cut(df_test["actual"], bins=bins, labels=labels)
range_rmse = df_test.groupby("range", observed=True).apply(
    lambda x: np.sqrt(mean_squared_error(x["actual"], x["pred"]))
).reset_index()
range_rmse.columns = ["range", "rmse"]
ax4.bar(range_rmse["range"].astype(str), range_rmse["rmse"],
        color="steelblue")
ax4.set_xlabel("Actual pKd Range")
ax4.set_ylabel("RMSE")
ax4.set_title("RMSE by pKd Range\n(where model struggles)")
ax4.tick_params(axis="x", rotation=45)

plt.suptitle("XGBoost DTI Model — Evaluation Report", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/evaluation_report.png", dpi=150)
plt.close()
print("Saved: results/evaluation_report.png")

# ── 4. Print final metrics summary ────────────────────────────────────────────
print(f"\n── Final Metrics Summary ─────────────")
print(f"RMSE:              {rmse:.4f}")
print(f"MSE:               {mse:.4f}")
print(f"R²:                {r2:.4f}")
print(f"Mean residual:     {residuals.mean():.4f}")
print(f"Std of residuals:  {residuals.std():.4f}")
print(f"Max overestimate:  {residuals.min():.4f}")
print(f"Max underestimate: {residuals.max():.4f}")

# ── 5. Save final metrics ──────────────────────────────────────────────────────
final_metrics = {
    "RMSE": rmse, "MSE": mse, "R2": r2,
    "residual_mean": residuals.mean(),
    "residual_std": residuals.std()
}
pd.DataFrame([final_metrics]).to_csv("results/final_metrics.csv", index=False)
print("\nSaved: results/final_metrics.csv")
print("\nDay 8 complete!")