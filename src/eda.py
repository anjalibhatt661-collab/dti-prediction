"""
Day 3 — Exploratory Data Analysis on DAVIS dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("results", exist_ok=True)

# ── 1. Load data ───────────────────────────────────────────────────────────────
df = pd.read_csv("data/raw/davis_raw.csv")
print(f"Dataset shape: {df.shape}")
print(f"\nFirst 3 rows:")
print(df[["Drug_ID", "Target_ID", "Y"]].head(3))

# ── 2. pKd transformation ──────────────────────────────────────────────────────
# Raw Kd in nM → pKd = -log10(Kd * 1e-9) = 9 - log10(Kd)
df["pKd"] = 9 - np.log10(df["Y"])
print(f"\npKd stats:")
print(df["pKd"].describe())

# ── 3. Plot 1 — Raw Kd distribution ───────────────────────────────────────────
plt.figure(figsize=(8, 4))
sns.histplot(df["Y"], bins=50, color="steelblue")
plt.title("Raw Kd Distribution")
plt.xlabel("Kd (nM)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("results/kd_distribution.png", dpi=150)
plt.close()
print("\nSaved: results/kd_distribution.png")

# ── 4. Plot 2 — pKd distribution ──────────────────────────────────────────────
plt.figure(figsize=(8, 4))
sns.histplot(df["pKd"], bins=50, color="darkorange")
plt.title("pKd Distribution (after log transform)")
plt.xlabel("pKd")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("results/pkd_distribution.png", dpi=150)
plt.close()
print("Saved: results/pkd_distribution.png")

# ── 5. Plot 3 — Pairs per drug ────────────────────────────────────────────────
pairs_per_drug = df.groupby("Drug_ID").size().sort_values(ascending=False)
plt.figure(figsize=(10, 4))
pairs_per_drug.plot(kind="bar", color="steelblue")
plt.title("Number of Protein Pairs per Drug")
plt.xlabel("Drug")
plt.ylabel("Count")
plt.xticks([])
plt.tight_layout()
plt.savefig("results/pairs_per_drug.png", dpi=150)
plt.close()
print("Saved: results/pairs_per_drug.png")

# ── 6. Plot 4 — pKd boxplot per drug (top 10) ─────────────────────────────────
top10_drugs = pairs_per_drug.head(10).index.tolist()
df_top10 = df[df["Drug_ID"].isin(top10_drugs)]
plt.figure(figsize=(12, 5))
sns.boxplot(data=df_top10, x="Drug_ID", y="pKd", palette="Blues")
plt.title("pKd Distribution for Top 10 Drugs")
plt.xlabel("Drug ID")
plt.ylabel("pKd")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("results/pkd_boxplot_top10.png", dpi=150)
plt.close()
print("Saved: results/pkd_boxplot_top10.png")

# ── 7. Missing values check ────────────────────────────────────────────────────
print(f"\nMissing values:")
print(df.isnull().sum())

# ── 8. Class balance check ────────────────────────────────────────────────────
# Standard threshold: pKd >= 7 = active binder
df["active"] = (df["pKd"] >= 7).astype(int)
active_count   = df["active"].sum()
inactive_count = len(df) - active_count
print(f"\nActive binders (pKd >= 7):   {active_count} ({100*active_count/len(df):.1f}%)")
print(f"Inactive binders (pKd < 7):  {inactive_count} ({100*inactive_count/len(df):.1f}%)")

# ── 9. Save processed data ────────────────────────────────────────────────────
df.to_csv("data/processed/davis_eda.csv", index=False)
print(f"\nSaved EDA data to data/processed/davis_eda.csv")
print("\nDay 3 complete!")