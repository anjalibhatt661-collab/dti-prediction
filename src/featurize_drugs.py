"""
Day 4 — Drug Featurization using Morgan Fingerprints (RDKit)
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import os

os.makedirs("data/processed", exist_ok=True)

# ── 1. Load EDA data ───────────────────────────────────────────────────────────
df = pd.read_csv("data/processed/davis_eda.csv")
print(f"Loaded dataset: {df.shape}")

# ── 2. Get unique drugs only (68 unique SMILES) ────────────────────────────────
unique_drugs = df[["Drug_ID", "Drug"]].drop_duplicates().reset_index(drop=True)
print(f"Unique drugs to featurize: {len(unique_drugs)}")

# ── 3. Morgan fingerprint function ────────────────────────────────────────────
# Radius 2, 1024 bits — standard settings used in most DTI papers
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

def smiles_to_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(1024)  # return zeros if SMILES is invalid
    fp = generator.GetFingerprintAsNumPy(mol)
    return fp

# ── 4. Generate fingerprints for all unique drugs ─────────────────────────────
print("\nGenerating Morgan fingerprints...")
fingerprints = []
valid_count = 0
invalid_count = 0

for _, row in unique_drugs.iterrows():
    fp = smiles_to_fingerprint(row["Drug"])
    fingerprints.append(fp)
    mol = Chem.MolFromSmiles(row["Drug"])
    if mol is not None:
        valid_count += 1
    else:
        invalid_count += 1
        print(f"  Invalid SMILES for drug: {row['Drug_ID']}")

print(f"Valid SMILES:   {valid_count}")
print(f"Invalid SMILES: {invalid_count}")

# ── 5. Build fingerprint DataFrame ────────────────────────────────────────────
fp_cols = [f"fp_{i}" for i in range(1024)]
fp_df = pd.DataFrame(fingerprints, columns=fp_cols)
fp_df.insert(0, "Drug_ID", unique_drugs["Drug_ID"].values)

print(f"\nFingerprint matrix shape: {fp_df.shape}")
print(f"Sample (first 10 bits of first drug):")
print(fp_df.iloc[0, 1:11].values)

# ── 6. Validate — check fingerprints are not all zeros ────────────────────────
all_zero = (fp_df[fp_cols].sum(axis=1) == 0).sum()
print(f"\nAll-zero fingerprints (invalid molecules): {all_zero}")
avg_bits_set = fp_df[fp_cols].sum(axis=1).mean()
print(f"Average bits set per fingerprint: {avg_bits_set:.1f} / 1024")

# ── 7. Save ───────────────────────────────────────────────────────────────────
fp_df.to_csv("data/processed/drug_fingerprints.csv", index=False)
print(f"\nSaved to data/processed/drug_fingerprints.csv")
print("\nDay 4 complete!")