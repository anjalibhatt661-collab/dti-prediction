# Drug–Target Interaction (DTI) Prediction

A machine learning pipeline that predicts **drug-protein binding affinity (pKd)** using Morgan molecular fingerprints, amino acid composition features, and XGBoost — with SHAP interpretability and an interactive Streamlit demo.

---

## 🧬 Project Overview

Drug discovery has a fundamental bottleneck: there are millions of candidate drug molecules and thousands of disease-relevant proteins. Experimentally testing every combination is slow and expensive. This project builds a computational model that predicts how strongly a drug molecule will bind to a target protein — without running the physical experiment.

**Key question:** Given a drug's chemical structure (SMILES) and a protein's amino acid sequence, how tightly will they bind?

---

## 📊 Dataset

- **DAVIS Benchmark Dataset** — 68 kinase inhibitor drugs × 442 kinase proteins
- **30,056 drug-protein pairs** with experimentally measured Kd binding affinities
- Binding affinity transformed to **pKd = 9 - log10(Kd)** for stable model training
- Source: [DeepDTA (Öztürk et al., 2018)](https://github.com/hkmztrk/DeepDTA)

---

## ⚙️ Pipeline
SMILES string → Morgan Fingerprints (1024 bits, radius=2, RDKit)
↓
Protein sequence → Amino Acid Composition (20 features) + length
↓
XGBoost Regressor (500 estimators)
↓
Predicted pKd + SHAP explanation

---

## 📈 Results

| Model | RMSE | R² |
|---|---|---|
| Random Forest (baseline) | 0.637 | 0.462 |
| **XGBoost** | **0.561** | **0.583** |

XGBoost explains **58.3% of variance** in binding affinity on the held-out test set.

> **Note on split strategy:** Random splitting was used to demonstrate model learning on this small dataset (68 drugs). A cold-drug split (unseen drugs at test time) was also evaluated — performance drops significantly, reflecting the genuine difficulty of generalizing to new chemical scaffolds. This is acknowledged as a limitation and direction for future work.

---

## 🔍 SHAP Interpretability

SHAP (SHapley Additive exPlanations) values were computed to explain individual predictions:

- **Top drug feature:** Morgan fingerprint bit 996 (specific chemical substructure)
- **Top protein feature:** Sequence length and histidine (H) composition
- Model learns from **both** drug and protein sides of the interaction

---

## 🖥️ Streamlit Demo App

Interactive app where you can input any drug SMILES + protein sequence and get:
- Predicted binding affinity (pKd)
- Estimated Kd in nM
- Binding strength classification
- SHAP feature explanation chart

**Run locally:**

```bash
streamlit run app/streamlit_app.py
```

---

## 🗂️ Project Structure
dti-prediction/
├── data/
│   ├── raw/              # Downloaded DAVIS files
│   └── processed/        # Featurized training table
├── src/
│   ├── data_loader.py    # Load and assemble DAVIS dataset
│   ├── eda.py            # Exploratory data analysis + pKd transform
│   ├── featurize_drugs.py    # Morgan fingerprint generation
│   ├── featurize_proteins.py # Amino acid composition features
│   ├── train_baseline.py     # Random Forest baseline
│   ├── train_xgboost.py      # XGBoost model training
│   ├── evaluate.py           # Evaluation report + residual analysis
│   └── explain.py            # SHAP interpretability plots
├── app/
│   └── streamlit_app.py  # Interactive demo app
├── results/
│   ├── models/           # Saved model files
│   ├── shap_summary.png
│   ├── shap_bar.png
│   ├── evaluation_report.png
│   └── ...
├── requirements.txt
└── README.md

---

## 🛠️ Setup & Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/dti-prediction.git
cd dti-prediction

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python src/data_loader.py
python src/eda.py
python src/featurize_drugs.py
python src/featurize_proteins.py
python src/train_baseline.py
python src/train_xgboost.py
python src/evaluate.py
python src/explain.py

# Launch the app
streamlit run app/streamlit_app.py
```

---

## 📦 Requirements
rdkit
xgboost
scikit-learn
pandas
numpy
matplotlib
seaborn
shap
streamlit
joblib

---

## 🔮 Future Work

- Graph Neural Networks (GNN) on molecular graphs instead of fingerprints
- Protein language model embeddings (ESM-2) instead of AAC features
- Cold-drug / cold-target split evaluation for realistic generalization
- Hyperparameter optimization with Optuna
- Deployment on Streamlit Cloud

---

## 👩‍💻 Author

**Anjali Bhatt**
B.Tech Bioinformatics, IILM University, Greater Noida (Batch 2025–2029)
GitHub: [anjalibhatt661-collab](https://github.com/anjalibhatt661-collab)

---

## 📄 References

- Öztürk, H., Özgür, A., & Ozkirimli, E. (2018). DeepDTA: deep drug–target binding affinity prediction. *Bioinformatics*, 34(17), i821–i829.
- Davis, M. I., et al. (2011). Comprehensive analysis of kinase inhibitor selectivity. *Nature Biotechnology*, 29(11), 1046–1051.
- Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.