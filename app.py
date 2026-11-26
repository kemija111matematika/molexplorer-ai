import streamlit as st
import pubchempy as pcp
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from sklearn.ensemble import RandomForestRegressor
import py3Dmol
from stmol import showmol
 
st.set_page_config(page_title="MolExplorer AI 4.1", layout="wide")
 
MOLECULE_DB = {
    "aspirin": ("Aspirin (Acetilsalicilna kiselina)", "C9H8O4", "CC(=O)OC1=CC=CC=C1C(=O)O", "Lijek (Analgetik / Antipiretik)", "Ublažavanje bolova, snižavanje temperature i sprječavanje krvnih ugrušaka.", "Oralno (tablete ili šumeće tablete s vodom nakon jela). Lako se apsorbira u probavnom sustavu."),
    "acetilsalicilna kiselina": ("Aspirin (Acetilsalicilna kiselina)", "C9H8O4", "CC(=O)OC1=CC=CC=C1C(=O)O", "Lijek (Analgetik / Antipiretik)", "Ublažavanje bolova, snižavanje temperature i sprječavanje nastanka krvnih ugrušaka.", "Oralno (tablete ili šumeće tablete s vodom nakon obroka)."),
    "kofein": ("Kofein (Caffeine)", "C8H10N4O2", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "Prirodni stimulans (Alkaloid)", "Smanjenje osjećaja umora te povećanje budnosti i koncentracije.", "Oralno (kava, čaj, kakao ili tablete). Vrlo se brzo apsorbira i prolazi krvno-moždanu barijeru."),
    "caffeine": ("Kofein (Caffeine)", "C8H10N4O2", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "Prirodni stimulans (Alkaloid)", "Povećanje budnosti i koncentracije.", "Oralno (kava, čaj ili tablete)."),
    "paracetamol": ("Paracetamol", "C8H9NO2", "CC(=O)NC1=CC=C(O)C=C1", "Lijek (Analgetik / Antipiretik)", "Snižavanje povišene temperature i ublažavanje bolova.", "Oralno (tablete, sirup) ili rektalno (čepići). Za razliku od aspirina, ne oštećuje želučanu sluznicu."),
    "ibuprofen": ("Ibuprofen", "C13H18O2", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O", "Nesteroidni protuupalni lijek", "Liječenje boli, upala i groznice (zubobolja, glavobolja, bolovi u mišićima).", "Oralno (tablete, kapsule, sirup) ili lokalno (gel). Slabo je topljiv u vodi pa se često proizvodi u obliku soli za brže djelovanje."),
    "penicilin": ("Penicilin G (Benzilpenicilin)", "C16H18N2O4S", "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C", "Antibiotik", "Liječenje teških bakterijskih infekcija (upala pluća, meningitis, streptokokne infekcije).", "Parenteralno (injekcijom u mišić ili venu). Ne uzima se kao obična tableta jer ga želučana kiselina razgrađuje."),
    "penicillin": ("Penicilin G (Benzilpenicilin)", "C16H18N2O4S", "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C", "Antibiotik", "Liječenje bakterijskih infekcija.", "Injekcijom (intravenski ili intramuskularno) jer ga želučana kiselina razgrađuje."),
    "vitamin c": ("Vitamin C (Askorbinska kiselina)", "C6H8O6", "C(C(C1C(=C(C(=O)O1)O)O)O)O", "Vitamin / Antioksidans", "Jačanje imuniteta, sinteza kolagena i bolja apsorpcija željeza.", "Oralno (voće, povrće, tablete, šumeće tablete). Zbog mnogo -OH skupina izrazito je topljiv u vodi."),
    "glukoza": ("Glukoza (Grožđani šećer)", "C6H12O6", "C(C1C(C(C(C(O1)O)O)O)O)O", "Ugljikohidrat (Monosaharid)", "Brza nadoknada energije za mozak i mišiće te liječenje niskog šećera u krvi.", "Oralno (hrana, energetski napitci) ili intravenski (infuzija u bolnici)."),
    "dopamin": ("Dopamin", "C8H11NO2", "C1=CC(=C(C=C1CCN)O)O", "Neurotransmiter / Hitni lijek", "Regulira motivaciju i pokrete u mozgu. Kao hitni lijek koristi se za podizanje krvnog tlaka kod šoka.", "Isključivo intravenski (infuzijom u bolnici) jer kao tableta ne prolazi krvno-moždanu barijeru."),
    "etanol": ("Etanol (Etilni alkohol)", "C2H6O", "CCO", "Alkohol / Dezinficijens", "Uništavanje bakterija i virusa na koži i površinama (70%-tna otopina).", "Lokalno na kožu kao antiseptik. Nije lijek za unutarnju upotrebu jer u većim količinama djeluje toksično na jetru."),
    "octena kiselina": ("Octena kiselina (Etanska kiselina)", "C2H4O2", "CC(=O)O", "Karboksilna kiselina", "Konzerviranje hrane, regulacija kiselosti i ekološko čišćenje.", "Oralno isključivo jako razrijeđena u prehrani (kuhinjski ocat 4–9%). Koncentrirana kiselina je opasna."),
    "benzen": ("Benzen", "C6H6", "C1=CC=CC=C1", "Aromatski ugljikovodik", "Industrijska sirovina za proizvodnju plastike, najlona, boja i lijekova.", "NE KONZUMIRA SE! Benzen je izrazito toksičan i kancerogen industrijski spoj."),
    "benzin": ("Benzin (Motorni benzin / Smjesa ugljikovodika)", "C8H18", "CCCCCCCC", "Pogonsko gorivo (Smjesa alkana)", "Koristi se isključivo kao pogonsko gorivo za motore s unutarnjim izgaranjem.", "NE KONZUMIRA SE! Benzin je izrazito toksična, zapaljiva i opasna smjesa ugljikovodika."),
    "metanol": ("Metanol (Metilni alkohol)", "CH4O", "CO", "Industrijski alkohol / Otapalo", "Koristi se u kemijskoj industriji, kao otapalo i gorivo.", "NE KONZUMIRA SE! Metanol je smrtonosan otrov koji uzrokuje sljepoću i otkazivanje organa.")
}
 
def detect_functional_groups(mol):
    patterns = {
        "Hidroksilna skupina (-OH) [Alkoholi / Fenoli]": "[OX2H]",
        "Karboksilna skupina (-COOH) [Karboksilne kiseline]": "[CX3](=O)[OX2H1]",
        "Karbonilna skupina (C=O) [Aldehidi / Ketoni]": "[CX3]=[OX1]",
        "Esterska skupina (-COO-) [Esteri]": "[#6][CX3](=O)[OX2H0][#6]",
        "Amino skupina (-NH2 / -NH-) [Amini]": "[NX3;H2,H1;!$(NC=O)]",
        "Amidna skupina (-CONH-) [Amidi]": "[NX3][CX3](=[OX1])[#6]",
        "Aromatski prsten [Aromatski spojevi]": "c1ccccc1"
    }
    found = list()
    for name, smarts in patterns.items():
        substruct = Chem.MolFromSmarts(smarts)
        if substruct and mol.HasSubstructMatch(substruct):
            found.append(name)
    return found
 
def get_molecular_features(mol):
    mol_wt = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    rot_bonds = Descriptors.NumRotatableBonds(mol)
    aromatic_atoms = sum(mol.GetAtomWithIdx(i).GetIsAromatic() for i in range(mol.GetNumAtoms()))
    aromatic_proportion = aromatic_atoms / mol.GetNumAtoms() if mol.GetNumAtoms() > 0 else 0
    return (mol_wt, logp, rot_bonds, aromatic_proportion)
 
@st.cache_resource
def train_solubility_model():
    dataset = (
        ("CC(=O)Oc1ccccc1C(=O)O", -1.74), ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", -1.00),
        ("CC(=O)Nc1ccc(O)cc1", -1.03), ("OCC1OC(O)C(O)C(O)C1O", 0.70),
        ("CC(C)Cc1ccc(cc1)C(C)C(=O)O", -3.60), ("CCO", 1.10),
        ("c1ccccc1", -1.64), ("ClC(Cl)Cl", -1.21), ("CC(=O)O", 1.20),
        ("CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O", -2.85),
        ("NCCc1ccc(O)c(O)c1", -0.35), ("C1CCCCC1", -3.18),
        ("CCCCCC", -3.95), ("CCCCCCCC", -5.23), ("c1ccc2ccccc2c1", -3.61),
        ("c1ccc2cc3ccccc3cc2c1", -6.40), ("O=C(O)c1ccccc1", -1.56), ("Nc1ccccc1", -0.41)
    )
    X = list()
    y = list()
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
            comp = compounds
            return (query.capitalize(), comp.molecular_formula, comp.isomeric_smiles, "Spoj iz svjetske baze PubChem", "Kemijski spoj dohvaćen iz međunarodne baze podataka PubChem.", "Način primjene i sigurnost ovise o specifičnoj namjeni spoja. Provjeri sigurnosne listove (MSDS) prije rukovanja.")
    except Exception:
        pass
    return None
 
def render_3d(mol, width=450, height=380):
    mol_3d = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol_3d, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol_3d)
    mol_block = Chem.MolToMolBlock(mol_3d)
    view = py3Dmol.view(width=width, height=height)
    view.addModel(mol_block, 'mol')
    view.setStyle({'stick': {}, 'sphere': {'scale': 0.25}})
    view.zoomTo()
    showmol(view, height=height, width=width)
 
st.title("🧪 MolExplorer AI 4.1")
st.write("Interaktivni 3D laboratorij, medicinska primjena lijekova i AI analiza molekula.")
 
st.sidebar.header("⚙️ Izbornik laboratorija")
mode = st.sidebar.radio("Odaberi alat:", ("💊 Lijekovi i primjena spojeva", "⚖️ Usporedba dva spoja", "🧬 Laboratorij: Napravi molekulu"))
 
st.sidebar.markdown("---")
st.sidebar.subheader("📚 Brzi odabir lijekova i spojeva")
st.sidebar.write("*Aspirin, Ibuprofen, Paracetamol, Penicilin, Kofein, Vitamin C, Glukoza, Dopamin, Etanol, Benzen, Benzin, Metanol*")
st.sidebar.caption("⚠️ Napomena: Aplikacija je edukativni alat iz kemije i ne služi kao medicinski savjet.")
 
if mode == "💊 Lijekovi i primjena spojeva":
    user_input = st.text_input("Upiši naziv lijeka ili spoja (na hrvatskom ili engleskom):", "Aspirin")
    if user_input:
        result = find_molecule(user_input)
        if result:
            display_name, formula, smiles, category, purpose, consumption = result
            mol = Chem.MolFromSmiles(smiles)
            features = get_molecular_features(mol)
            mol_weight, logp, rot_bonds, arom_prop = features
            h_donors = Descriptors.NumHDonors(mol)
            h_acceptors = Descriptors.NumHAcceptors(mol)
            predicted_logs = solubility_model.predict(np.array(features).reshape(1, -1)).item()
            func_groups = detect_functional_groups(mol)
 
            col1, col2 = st.columns(2)
            with col1:
                st.subheader(f"📋 {display_name}")
                st.caption(f"Kategorija: **{category}** | Formula: **{formula}** | Masa: **{mol_weight:.2f} g/mol**")
                st.info(f"🎯 **Za što se koristi:**\n\n{purpose}")
                
                if "NE KONZUMIRA" in consumption:
                    st.error(f"☠️ **UPOZORENJE O SIGURNOSTI:**\n\n{consumption}")
                else:
                    st.success(f"💊 **Kako se konzumira i zašto:**\n\n{consumption}")
                    
                st.divider()
                st.subheader("🔍 Funkcionalne skupine u molekuli")
                if func_groups:
                    for fg in func_groups:
                        st.write(f"✅ {fg}")
                else:
                    st.write("Nema složenih funkcionalnih skupina.")
 
            with col2:
                st.subheader("🧬 Interaktivni 3D model")
                render_3d(mol, width=500, height=380)
                st.divider()
                st.subheader("🤖 AI Analiza apsorpcije i topljivosti")
                c_a, c_b = st.columns(2)
                with c_a:
                    st.metric(label="AI Topljivost LogS (mol/L)", value=f"{predicted_logs:.2f}")
                with c_b:
                    st.metric(label="Lipofilnost (LogP)", value=f"{logp:.2f}")
 
                rules_broken = sum((mol_weight > 500, logp > 5, h_donors > 5, h_acceptors > 10))
                if rules_broken <= 1:
                    st.write("✅ **Lipinskijevo pravilo:** Ima fizikalna svojstva za prolaz kroz membrane (napomena: pravilo ne procjenjuje toksičnost!).")
                else:
                    st.write("⚠️ **Lipinskijevo pravilo:** Teža apsorpcija kroz probavni sustav.")
        else:
            st.warning("Spoj nije pronađen. Pokušaj s nekim od predloženih lijekova s lijeve strane.")
 
elif mode == "⚖️ Usporedba dva spoja":
    st.subheader("⚖️ Usporedba dvaju lijekova ili spojeva")
    c1, c2 = st.columns(2)
    with c1:
        mol1_name = st.text_input("Prvi spoj:", "Aspirin")
    with c2:
        mol2_name = st.text_input("Drugi spoj:", "Penicilin")
 
    res1 = find_molecule(mol1_name)
    res2 = find_molecule(mol2_name)
 
    if res1 and res2:
        col1, col2 = st.columns(2)
        for col, res in zip((col1, col2), (res1, res2)):
            name, formula, smiles, cat, purp, cons = res
            mol = Chem.MolFromSmiles(smiles)
            feats = get_molecular_features(mol)
            pred_logs = solubility_model.predict(np.array(feats).reshape(1, -1)).item()

            with col:
                st.markdown(f"### {name}")
                st.write(f"**Formula:** {formula} | **Masa:** {feats:.2f} g/mol")
                st.info(f"**Primjena:** {purp}")
                if "NE KONZUMIRA" in cons:
                    st.error(f"**Upozorenje:** {cons}")
                else:
                    st.success(f"**Konzumacija:** {cons}")
                st.metric("AI Topljivost (LogS)", f"{pred_logs:.2f}")
                render_3d(mol, width=420, height=340)
    else:
        st.info("Upiši dva valjana naziva spojeva za usporedbu.")
 
else:
    st.subheader("🧬 Virtualni laboratorij: Kako struktura mijenja svojstva?")
    st.write("Odaberi kemijsku promjenu i promatraj kako se mijenjaju 3D oblik i topljivost u vodi.")
 
    experiment = st.selectbox(
        "Odaberi kemijsku transformaciju:",
        (
            "Etan (CH3-CH3) ➔ Etanol (dodavanje -OH skupine)",
            "Benzen (C6H6) ➔ Fenol (dodavanje -OH skupine)",
            "Benzen (C6H6) ➔ Benzojeva kiselina (dodavanje -COOH skupine)",
            "Benzen (C6H6) ➔ Anilin (dodavanje -NH2 skupine)"
        )
    )
 
    experiments_map = {
        "Etan (CH3-CH3) ➔ Etanol (dodavanje -OH skupine)": ("Etan", "CC", "Etanol", "CCO", "Dodavanjem hidroksilne (-OH) skupine nepolarni plin etan postaje polarni alkohol etanol koji se koristi kao dezinficijens."),
        "Benzen (C6H6) ➔ Fenol (dodavanje -OH skupine)": ("Benzen", "c1ccccc1", "Fenol", "Oc1ccccc1", "Dodavanjem -OH skupine na aromatski prsten nastaje fenol, koji stvara vodikove veze i puno je topljiviji u vodi."),
        "Benzen (C6H6) ➔ Benzojeva kiselina (dodavanje -COOH skupine)": ("Benzen", "c1ccccc1", "Benzojeva kiselina", "O=C(O)c1ccccc1", "Karboksilna (-COOH) skupina daje molekuli kisela svojstva (koristi se kao konzervans u hrani)."),
        "Benzen (C6H6) ➔ Anilin (dodavanje -NH2 skupine)": ("Benzen", "c1ccccc1", "Anilin", "Nc1ccccc1", "Amino (-NH2) skupina pretvara benzen u bazični spoj anilin, koji je osnova za proizvodnju boja i lijekova.")
    }
 
    name_before, smiles_before, name_after, smiles_after, explanation = experiments_map[experiment]
    st.success(f"**Objašnjenje reakcije:** {explanation}")
 
    col1, col2 = st.columns(2)
    for col, title, smi in zip((col1, col2), (f"Prije: {name_before}", f"Poslije: {name_after}"), (smiles_before, smiles_after)):
        mol = Chem.MolFromSmiles(smi)
        feats = get_molecular_features(mol)
        pred = solubility_model.predict(np.array(feats).reshape(1, -1)).item()
        with col:
            st.markdown(f"### {title}")
            st.metric("AI Topljivost (LogS)", f"{pred:.2f}")
            render_3d(mol, width=400, height=340)