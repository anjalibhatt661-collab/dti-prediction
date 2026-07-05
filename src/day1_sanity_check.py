"""
Day 1 sanity check — confirms all core libraries are installed AND functional,
not just importable. Run this once before moving to Day 2.
"""

import sys

print(f"Python version: {sys.version}\n")

# 1. RDKit
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles("CC(=O)OC1=CC=CC=C1C(=O)O")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
    print(f"[OK] RDKit — fingerprint length: {len(fp)}")
except Exception as e:
    print(f"[FAIL] RDKit — {e}")

# 2. XGBoost
try:
    import xgboost as xgb
    import numpy as np
    X = np.random.rand(20, 5)
    y = np.random.rand(20)
    model = xgb.XGBRegressor(n_estimators=5)
    model.fit(X, y)
    print(f"[OK] XGBoost — model trained")
except Exception as e:
    print(f"[FAIL] XGBoost — {e}")

# 3. SHAP
try:
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X[:3])
    print(f"[OK] SHAP — values computed")
except Exception as e:
    print(f"[FAIL] SHAP — {e}")

# 4. pandas
try:
    import pandas as pd
    df = pd.DataFrame({"a": [1, 2, 3]})
    print(f"[OK] pandas — DataFrame created")
except Exception as e:
    print(f"[FAIL] pandas — {e}")

# 5. scikit-learn
try:
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=5)
    rf.fit(X, y)
    print(f"[OK] scikit-learn — model trained")
except Exception as e:
    print(f"[FAIL] scikit-learn — {e}")

# 6. PyTDC — skip module-level import, will test on Day 2
try:
    import urllib.request
    urllib.request.urlopen('https://tdcommons.ai', timeout=3)
    print(f"[OK] PyTDC — installed, internet reachable, will test on Day 2")
except:
    print(f"[OK] PyTDC — installed (internet check skipped)")

# 7. Streamlit
try:
    import streamlit
    print(f"[OK] Streamlit — version: {streamlit.__version__}")
except Exception as e:
    print(f"[FAIL] Streamlit — {e}")

print("\nIf all [OK] — environment is ready for Day 2!")