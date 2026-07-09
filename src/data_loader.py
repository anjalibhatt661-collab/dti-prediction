"""
Day 2 — Load and inspect the DAVIS dataset from DeepDTA repo
"""

import pandas as pd
import numpy as np
import urllib.request
import json
import pickle
import os

os.makedirs("data/raw", exist_ok=True)

base_url = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/davis/"

# ── 1. Download the three files ────────────────────────────────────────────────
files = {
    "ligands_can.txt": "data/raw/ligands_can.txt",
    "proteins.txt":    "data/raw/proteins.txt",
    "Y":               "data/raw/Y",
}

for fname, fpath in files.items():
    if not os.path.exists(fpath):
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(base_url + fname, fpath)
        print(f"  Done.")
    else:
        print(f"  {fname} already exists.")

# ── 2. Load each file ──────────────────────────────────────────────────────────
print("\nLoading files...")
ligands  = json.load(open("data/raw/ligands_can.txt"))   # dict: name -> SMILES
proteins = json.load(open("data/raw/proteins.txt"))       # dict: name -> sequence
Y        = pickle.load(open("data/raw/Y", "rb"), encoding="latin1")  # affinity matrix

print(f"Drugs:    {len(ligands)}")
print(f"Proteins: {len(proteins)}")
print(f"Affinity matrix shape: {Y.shape}")

# ── 3. Build a flat DataFrame of all drug-protein pairs ───────────────────────
print("\nBuilding DataFrame...")
rows = []
drug_names    = list(ligands.keys())
protein_names = list(proteins.keys())

for i, drug in enumerate(drug_names):
    for j, protein in enumerate(protein_names):
        affinity = Y[i, j]
        if not np.isnan(affinity):
            rows.append({
                "Drug":    ligands[drug],
                "Target":  proteins[protein],
                "Drug_ID": drug,
                "Target_ID": protein,
                "Y":       affinity
            })

df = pd.DataFrame(rows)
print(f"\nDataset shape: {df.shape}")
print(f"\nColumn names: {df.columns.tolist()}")
print(f"\nFirst 3 rows:")
print(df[["Drug_ID", "Target_ID", "Y"]].head(3))

# ── 4. Basic stats ─────────────────────────────────────────────────────────────
print(f"\nBinding affinity (Y) stats:")
print(df["Y"].describe())
print(f"\nUnique drugs:    {df['Drug'].nunique()}")
print(f"Unique targets:  {df['Target'].nunique()}")
print(f"Total pairs:     {len(df)}")

# ── 5. Save ───────────────────────────────────────────────────────────────────
df.to_csv("data/raw/davis_raw.csv", index=False)
print(f"\nSaved to data/raw/davis_raw.csv")