"""
Day 10-11 — Streamlit Demo App for DTI Prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, Draw
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DTI Prediction",
    page_icon="💊",
    layout="wide"
)

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("results/models/xgb_model.joblib")

@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)

model    = load_model()
explainer = load_explainer(model)

# ── Constants ──────────────────────────────────────────────────────────────────
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
generator   = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

# ── Feature functions ──────────────────────────────────────────────────────────
def smiles_to_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return generator.GetFingerprintAsNumPy(mol)

def sequence_to_features(sequence):
    sequence = sequence.upper()
    length   = len(sequence)
    aac = [sequence.count(aa) / length for aa in AMINO_ACIDS]
    return np.array(aac + [length / 1000.0])

def predict(smiles, sequence):
    fp   = smiles_to_fp(smiles)
    prot = sequence_to_features(sequence)
    if fp is None:
        return None, None
    features = np.concatenate([fp, prot]).reshape(1, -1)
    pred     = model.predict(features)[0]
    sv       = explainer.shap_values(features)[0]
    return pred, sv

# ── Preset examples ────────────────────────────────────────────────────────────
PRESETS = {
    "Erlotinib + EGFR (known inhibitor)": {
        "smiles":   "COCCOC1=CC2=C(C=C1OCCOC)C(=NC=N2)NC3=CC=CC(=C3)C#C",
        "sequence": "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQCHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPSIATGMVGALLLLLVVALGIGLFMRRRHIVRKRTLRRLLQERELVEPLTPSGEAPNQALLRILKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTPQHVKITDFGLAKLLGAEEKEYHAEGGKVPIKWMALESILHRIYTHQSDVWSYGVTVWELMTFGSKPYDGIPASEISSILEKGERLPQPPICTIDVYMIMVKCWMIDADSRPKFRELIIEFSKMARDPQRYLVIQGDERMHLPSPTDSNFYRALMDEEDMDDVVDADEYLIPQQGFFSSPSTSRTPLLSSLSATSNNSTVACIDRNGLQSCPIKEDSFLQRYSSDPTGALTEDSIDDTFLPVPEYINQSVPKRPAGSVQNPVYHNQPLNPAPSRDPHYQDPHSTAVGNPEYLNTVQPTCVNSTFDSPAHWAQKGSHQISLDNPDYQQDFFPKEAKPNGIFKGSTAENAEYLRVAPQSSEFIGA",
    },
    "Imatinib + ABL1 (cancer drug)": {
        "smiles":   "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
        "sequence": "MGPSENDPNLFVALYDFVASGDNTLSITKGEKLRVLGYNHNGEWCEAQTKNGQGWVPSNYITPVNSLEKHSWYHGPVSRNAAEYLLSSGINGSFLVRESESSPGQRSISLRYEGRVYHYRINTASDGKLYVSSESRFNTLAELVHHHSTVADGLITTLHYPAP",
    },
    "Gefitinib + EGFR": {
        "smiles":   "COC1=CC2=C(C=C1)C(=NC=N2)NC3=CC(=C(C=C3)F)Cl",
        "sequence": "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNN",
    },
}

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("💊 Drug–Target Interaction Predictor")
st.markdown("""
Predict the **binding affinity (pKd)** between a drug molecule and a protein target
using Morgan fingerprints + amino acid composition features + XGBoost.

*Built on the DAVIS kinase inhibitor benchmark dataset.*
""")

st.divider()

# Sidebar
with st.sidebar:
    st.header("⚡ Quick Presets")
    st.markdown("Load a known drug-target pair:")
    for name in PRESETS:
        if st.button(name, use_container_width=True):
            st.session_state["smiles"]   = PRESETS[name]["smiles"]
            st.session_state["sequence"] = PRESETS[name]["sequence"]

    st.divider()
    st.markdown("**Model info**")
    st.markdown("- Dataset: DAVIS (30,056 pairs)")
    st.markdown("- Model: XGBoost")
    st.markdown("- RMSE: 0.561")
    st.markdown("- R²: 0.583")

# Main input
col1, col2 = st.columns(2)

with col1:
    st.subheader("🧪 Drug (SMILES)")
    smiles = st.text_area(
        "Enter SMILES string:",
        value=st.session_state.get("smiles", ""),
        height=120,
        placeholder="e.g. CC(=O)OC1=CC=CC=C1C(=O)O"
    )
    if smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            st.success("✅ Valid SMILES")
            img = Draw.MolToImage(mol, size=(300, 200))
            st.image(img, caption="Molecule structure")
        else:
            st.error("❌ Invalid SMILES string")

with col2:
    st.subheader("🧬 Protein (Sequence)")
    sequence = st.text_area(
        "Enter amino acid sequence:",
        value=st.session_state.get("sequence", ""),
        height=120,
        placeholder="e.g. MKVLSLLVLFSSAYSRGVFRR..."
    )
    if sequence:
        clean = sequence.upper().strip()
        valid_aa = set(AMINO_ACIDS)
        invalid  = set(clean) - valid_aa - {" ", "\n"}
        if invalid:
            st.warning(f"⚠️ Unknown characters: {invalid}")
        else:
            st.success(f"✅ Valid sequence — {len(clean)} amino acids")

st.divider()

# Predict button
if st.button("🔮 Predict Binding Affinity", type="primary", use_container_width=True):
    if not smiles or not sequence:
        st.error("Please enter both a SMILES string and a protein sequence.")
    else:
        with st.spinner("Running prediction..."):
            pred, sv = predict(smiles, sequence.upper().strip())

        if pred is None:
            st.error("Invalid SMILES — could not generate fingerprint.")
        else:
            st.divider()
            st.subheader("📊 Prediction Results")

            # Metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted pKd", f"{pred:.3f}")
            kd_nm = 10 ** (9 - pred)
            m2.metric("Estimated Kd", f"{kd_nm:.1f} nM")
            binding = "Strong 💪" if pred >= 7 else "Moderate 👍" if pred >= 6 else "Weak 👎"
            m3.metric("Binding Strength", binding)

            st.info(f"""
            **Interpretation:** pKd of **{pred:.2f}** corresponds to a Kd of ~{kd_nm:.1f} nM.
            {'Strong binding — this pair would be considered an active hit in drug screening.' if pred >= 7 else 'Moderate binding — may require optimization.' if pred >= 6 else 'Weak binding — this pair is unlikely to be therapeutically relevant.'}
            """)

            # SHAP explanation
            st.subheader("🔍 SHAP Feature Explanation")
            st.markdown("Which features drove this prediction:")

            feature_names = (
                [f"fp_{i}" for i in range(1024)] +
                [f"aac_{aa}" for aa in AMINO_ACIDS] +
                ["seq_length_norm"]
            )

            top_pos = np.argsort(sv)[-10:][::-1]
            top_neg = np.argsort(sv)[:10]
            top_idx = np.concatenate([top_pos, top_neg])
            top_sv  = sv[top_idx]
            top_nm  = [feature_names[i] for i in top_idx]

            fig, ax = plt.subplots(figsize=(10, 6))
            colors = ["darkorange" if v > 0 else "steelblue" for v in top_sv]
            ax.barh(range(len(top_sv)), top_sv[::-1], color=colors[::-1])
            ax.set_yticks(range(len(top_sv)))
            ax.set_yticklabels(top_nm[::-1], fontsize=9)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP value (orange = increases pKd, blue = decreases)")
            ax.set_title("Top 10 Positive & Negative Feature Contributions")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

st.divider()
st.caption("Built by Anjali Bhatt | B.Tech Bioinformatics, IILM University | DAVIS Dataset | XGBoost + SHAP")