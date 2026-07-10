"""
Day 5 — Protein Featurization using Amino Acid Composition
"""

import pandas as pd
import numpy as np
import os

os.makedirs("data/processed", exist_ok=True)

# ── 1. Load EDA data ───────────────────────────────────────────────────────────
df = pd.read_csv("data/processed/davis_eda.csv")
print(f"Loaded dataset: {df.shape}")

# ── 2. Get unique proteins ─────────────────────────────────────────────────────
unique_proteins = df[["Target_ID", "Target"]].drop_duplicates().reset_index(drop=True)
print(f"Unique proteins to featurize: {len(unique_proteins)}")

# ── 3. Amino acid composition function ────────────────────────────────────────
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"  # 20 standard amino acids

def sequence_to_aac(sequence):
    """Convert protein sequence to amino acid composition (20 features)."""
    sequence = sequence.upper()
    length = len(sequence)
    if length == 0:
        return np.zeros(20)
    aac = []
    for aa in AMINO_ACIDS:
        count = sequence.count(aa)
        aac.append(count / length)  # frequency, not raw count
    return np.array(aac)

def sequence_features(sequence):
    """Combine AAC with sequence length feature."""
    sequence = sequence.upper()
    aac = sequence_to_aac(sequence)
    length_feature = np.array([len(sequence) / 1000.0])  # normalized length
    return np.concatenate([aac, length_feature])

# ── 4. Generate features for all unique proteins ───────────────────────────────
print("\nGenerating protein features...")
protein_features = []

for _, row in unique_proteins.iterrows():
    features = sequence_features(row["Target"])
    protein_features.append(features)

# ── 5. Build protein feature DataFrame ────────────────────────────────────────
aac_cols = [f"aac_{aa}" for aa in AMINO_ACIDS]
all_cols  = aac_cols + ["seq_length_norm"]

prot_df = pd.DataFrame(protein_features, columns=all_cols)
prot_df.insert(0, "Target_ID", unique_proteins["Target_ID"].values)

print(f"Protein feature matrix shape: {prot_df.shape}")
print(f"\nSample features for first protein ({unique_proteins['Target_ID'].iloc[0]}):")
print(prot_df.iloc[0][aac_cols].round(3).to_string())
print(f"Sequence length (normalized): {prot_df.iloc[0]['seq_length_norm']:.3f}")

# ── 6. Validate ────────────────────────────────────────────────────────────────
# AAC rows should sum to ~1.0 (frequencies)
row_sums = prot_df[aac_cols].sum(axis=1)
print(f"\nAAC row sums (should all be ~1.0):")
print(f"  Min: {row_sums.min():.4f}, Max: {row_sums.max():.4f}, Mean: {row_sums.mean():.4f}")

# ── 7. Merge everything into one training table ────────────────────────────────
print("\nMerging drug fingerprints + protein features + labels...")

fp_df   = pd.read_csv("data/processed/drug_fingerprints.csv")
full_df = df[["Drug_ID", "Target_ID", "pKd"]].copy()

# Merge drug fingerprints
full_df = full_df.merge(fp_df, on="Drug_ID", how="left")

# Merge protein features
full_df = full_df.merge(prot_df, on="Target_ID", how="left")

print(f"Final training table shape: {full_df.shape}")
print(f"Columns: Drug_ID, Target_ID, pKd + {len(fp_df.columns)-1} drug features + {len(prot_df.columns)-1} protein features")

# ── 8. Check for missing values ────────────────────────────────────────────────
missing = full_df.isnull().sum().sum()
print(f"Missing values in final table: {missing}")

# ── 9. Save ───────────────────────────────────────────────────────────────────
full_df.to_csv("data/processed/davis_features.csv", index=False)
print(f"\nSaved to data/processed/davis_features.csv")
print("\nDay 5 complete!")