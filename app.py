import streamlit as st
import pubchempy as pcp
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from sklearn.ensemble import RandomForestRegressor
import py3Dmol
from stmol import showmol
 
st.set_page_config(page_title="MolExplorer AI 2.0", layout="wide")
 
# Proširena baza (Hrvatski i Engleski nazivi + školsko gradivo)
MOLECULE_DB = {
    "aspirin": ("Aspirin (Acetilsalicilna kiselina)", "C9H8O4", "CC(=O)OC1=CC=CC=C1C(=O)O"),
    "acetilsalicilna kiselina": ("Aspirin (Acetilsalicilna kiselina)", "C9H8O4", "CC(=O)OC1=CC=CC=C1C(=O)O"),
    "kofein": ("Kofein (Caffeine)", "C8H10N4O2", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    "caffeine": ("Kofein (Caffeine)", "C8H10N4O2", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
    "paracetamol": ("Paracetamol", "C8H9NO2", "CC(=O)NC1=CC=C(O)C=C1"),
    "glukoza": ("Glukoza (Glucose)", "C6H12O6", "C(C1C(C(C(C(O1)O)O)O)O)O"),
    "glucose": ("Glukoza (Glucose)", "C6H12O6", "C(C1C(C(C(C(O1)O)O)O)O)O"),
    "ibuprofen": ("Ibuprofen", "C13H18O2", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"),
    "penicilin": ("Penicilin G", "C16H18N2O4S", "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C"),
    "penicillin": ("Penicilin G", "C16H18N2O4S", "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C"),
    "dopamin": ("Dopamin", "C8H11NO2", "C1=CC(=C(C=C1CCN)O)O"),
    "dopamine": ("Dopamin", "C8H11NO2", "C1=CC(=C(C=C1CCN)O)O"),
    "etanol": ("Etanol (Alkohol)", "C2H6O", "CCO"),
    "ethanol": ("Etanol (Alkohol)", "C2H6O", "CCO"),
    "octena kiselina": ("Octena kiselina (Etanska)", "C2H4O2", "CC(=O)O"),
    "benzen": ("Benzen", "C6H6", "C1=CC=CC=C1"),
    "benzene": ("Benzen", "C6H6", "C1=CC=CC=C1"),
    "vitamin c": ("Vitamin C (Askorbinska kiselina)", "C6H8O6", "C(C(C1C(=C(C(=O)O1)O)O)O)O"),
    "metan": ("Metan", "CH4", "C"),
    "voda": ("Voda", "H2O", "O")
}
 
def get_molecular_features(mol):
    mol_wt = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    rot_bonds = Descriptors.NumRotatableBonds(mol)
    aromatic_atoms = sum([mol.GetAtomWithIdx(i).GetIsAromatic() for i in range(mol.GetNumAtoms())])
    aromatic_proportion = aromatic_atoms / mol.GetNumAtoms() if mol.GetNumAtoms() > 0 else 0
    return [mol_wt, logp, rot_bonds, aromatic_proportion]
 
@st.cache_resource
def train_solubility_model():
    dataset = [
        ("OCC3OC(OCC2OC(OC(C#N)c1ccccc1)C(O)C(O)C2O)C(O)C(O)C3O", -0.77),
        ("Cc1occc1C(=O)Nc2ccccc2", -3.30),
        ("CC(C)=CCCC(C)=CC(=O)", -2.06),
        ("c1ccc2c(c1)ccc3c2ccc4c5ccccc5ccc43", -7.87),
        ("c1ccsc1", -1.33),
        ("c2ccc1scnc1c2", -1.50),
        ("Clc1cc(Cl)c(c(Cl)c1)c2c(Cl)cccc2Cl", -7.32),
        ("CC12CCC3C(CCc4cc(O)ccc34)C2CCC1O", -5.03),
        ("ClC4=C(Cl)C5(Cl)C3C1CC(C2OC12)C3C4(Cl)C5(Cl)Cl", -6.29),
        ("COc5cc4OCC3Oc2c1CC(Oc1ccc2C(=O)C3c4cc5OC)C(C)=C", -4.42),
        ("O=C1NC(=O)NC(=O)C1(CC)c2ccccc2", -2.35),
        ("CC(=O)Oc1ccccc1C(=O)O", -1.74),
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", -1.00),
        ("CC(=O)Nc1ccc(O)cc1", -1.03),
        ("OCC1OC(O)C(O)C(O)C1O", 0.70),
        ("CC(C)Cc1ccc(cc1)C(C)C(=O)O", -3.60),
        ("CCO", 1.10),
        ("c1ccccc1", -1.64),
        ("ClC(Cl)Cl", -1.21),
        ("CC(=O)O", 1.20),
        ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", -1.02),
        ("CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O", -2.85),
        ("NCCc1ccc(O)c(O)c1", -0.35),
        ("C1CCCCC1", -3.18),
        ("CCCCCC", -3.95),
        ("CCCCCCCC", -5.23),
        ("c1ccc2ccccc2c1", -3.61),
        ("c1ccc2cc3ccccc3cc2c1", -6.40),
        ("O=C(O)c1ccccc1", -1.56),
        ("Nc1ccccc1", -0.41)
    ]
    X, y = [], []
    for smiles, logs in dataset:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            X.append(get_molecular_features(mol))
            y.append(logs)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(np.array(X), np.array(y))
    return model
 
solubility_model = train_solubility_model()
 
def find_molecule(query):
    q = query.strip().lower()
    if q in MOLECULE_DB:
        return MOLECULE_DB[q]
    try:
        compounds = pcp.get_compounds(query, 'name')
        if compounds:
            comp = compounds[0]
            return (query.capitalize(), comp.molecular_formula, comp.isomeric_smiles)
    except Exception:
        pass
    return None
 
def render_3d(mol, width=420, height=350):
    mol_3d = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol_3d, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol_3d)
    mol_block = Chem.MolToMolBlock(mol_3d)
    view = py3Dmol.view(width=width, height=height)
    view.addModel(mol_block, 'mol')
    view.setStyle({'stick': {}, 'sphere': {'scale': 0.25}})
    view.zoomTo()
    showmol(view, height=height, width=width)
 
# --- SUČELJE APLIKACIJE ---
st.title("🧪 MolExplorer AI 2.0")
st.write("Interaktivni 3D kemijski laboratorij i AI predviđanje svojstava molekula.")
 
# Izbornik sa strane (Sidebar)
st.sidebar.header("⚙️ Postavke laboratorija")
mode = st.sidebar.radio("Odaberi način rada:", ["🔬 Analiza jednog spoja", "⚖️ Usporedba dva spoja"])
 
st.sidebar.markdown("---")
st.sidebar.subheader("📚 Brzi odabir (Školsko gradivo)")
st.sidebar.write("Isprobaj upisati: *Aspirin, Kofein, Glukoza, Etanol, Benzen, Octena kiselina, Vitamin C, Ibuprofen, Penicilin, Dopamin*")
 
if mode == "🔬 Analiza jednog spoja":
    user_input = st.text_input("Upiši naziv spoja (na hrvatskom ili engleskom):", "Aspirin")
    
    if user_input:
        result = find_molecule(user_input)
        if result:
            display_name, formula, smiles = result
            mol = Chem.MolFromSmiles(smiles)
            features = get_molecular_features(mol)
            mol_weight, logp, rot_bonds, arom_prop = features
            h_donors = Descriptors.NumHDonors(mol)
            h_acceptors = Descriptors.NumHAcceptors(mol)
            predicted_logs = solubility_model.predict([features])[0]
 
            col1, col2 = st.columns(2)
            with col1:
                st.subheader(f"📊 {display_name}")
                st.write(f"**Molekulska formula:** {formula}")
                st.write(f"**Molekulska masa:** {mol_weight:.2f} g/mol")
                st.write(f"**SMILES zapis:** `{smiles}`")
                
                st.divider()
                st.subheader("🤖 AI Predviđanje topljivosti (LogS)")
                st.metric(label="Predviđeni LogS (mol/L)", value=f"{predicted_logs:.2f}")
                if predicted_logs > -2:
                    st.success("Vrlo dobro topljivo u vodi.")
                elif predicted_logs > -4:
                    st.info("Umjereno topljivo u vodi.")
                else:
                    st.warning("Slabo topljivo u vodi (lipofilno).")
 
                # Grafikon usporedbe topljivosti
                chart_data = pd.DataFrame({
                    "Spoj": ["Etanol", "Glukoza", "Kofein", display_name, "Ibuprofen", "Benzen"],
                    "LogS (Topljivost)": [1.10, 0.70, -1.00, round(predicted_logs, 2), -3.60, -1.64]
                }).set_index("Spoj")
                st.bar_chart(chart_data)
 
            with col2:
                st.subheader("🧬 Interaktivni 3D model")
                render_3d(mol, width=500, height=420)
                
                st.divider()
                st.subheader("💊 Lipinskijevo pravilo (Potencijal za lijek)")
                rules_broken = sum([mol_weight > 500, logp > 5, h_donors > 5, h_acceptors > 10])
                st.write(f"**LogP:** {logp:.2f} | **Donori H-veza:** {h_donors} | **Akceptori H-veza:** {h_acceptors}")
                if rules_broken <= 1:
                    st.success("Zadovoljava uvjete za oralni lijek.")
                else:
                    st.error(f"Krši {rules_broken} pravila – teža apsorpcija.")
        else:
            st.warning("Spoj nije pronađen. Pokušaj s nekim od predloženih spojeva s lijeve strane.")
 
else:
    st.subheader("⚖️ Usporedba dviju molekula")
    c1, c2 = st.columns(2)
    with c1:
        mol1_name = st.text_input("Prvi spoj:", "Etanol")
    with c2:
        mol2_name = st.text_input("Drugi spoj:", "Benzen")
 
    res1 = find_molecule(mol1_name)
    res2 = find_molecule(mol2_name)
 
    if res1 and res2:
        col1, col2 = st.columns(2)
        for col, res in zip([col1, col2], [res1, res2]):
            name, formula, smiles = res
            mol = Chem.MolFromSmiles(smiles)
            feats = get_molecular_features(mol)
            pred_logs = solubility_model.predict([feats])[0]
            with col:
                st.markdown(f"### {name}")
                st.write(f"**Formula:** {formula} | **Masa:** {feats[0]:.2f} g/mol")
                st.metric("AI Topljivost (LogS)", f"{pred_logs:.2f}")
                render_3d(mol, width=400, height=350)
    else:
        st.info("Upiši dva valjana naziva spojeva za usporedbu.")