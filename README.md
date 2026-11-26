# 🧪 MolExplorer AI: Interactive 3D Cheminformatics & Drug Discovery Tool
 
**MolExplorer AI** is an interactive web application that bridges organic chemistry, pharmacology, and machine learning. Built with Python and Streamlit, it allows students, educators, and chemistry enthusiasts to visualize 3D molecular structures, detect functional groups, and predict aqueous solubility using a Random Forest machine learning model.
 
🔗 **Live App:** [molexplorer-ai.streamlit.app](https://streamlit.app)
 
---
 
### ✨ Key Features
 
* **🧬 Interactive 3D Molecular Visualization:** Generates real-time 3D conformers using **RDKit** (MMFF94 force field optimization) and renders rotatable ball-and-stick models via **py3Dmol**.
* **🤖 AI Solubility Prediction (LogS):** Uses a **Random Forest Regressor** trained on experimental Delaney (ESOL) solubility data to predict aqueous solubility based on molecular descriptors (Molecular Weight, LogP, Rotatable Bonds, and Aromatic Proportion).
* **💊 Pharmacological & Clinical Insights:** Explains therapeutic indications, routes of administration (e.g., oral vs. intravenous), and evaluates drug-likeness using **Lipinski's Rule of Five**.
* **🔍 Automated Functional Group Detector:** Scans SMILES structures using SMARTS patterns to identify key organic functional groups (hydroxyl, carboxyl, ester, amine, amide, and aromatic rings).
* **⚖️ Side-by-Side Comparison & Virtual Lab:** Allows users to compare two drugs/compounds directly or simulate how adding functional groups changes molecular geometry and solubility.
 
---
 
### 🛠️ Tech Stack
 
* **Language:** Python
* **Cheminformatics:** RDKit, PubChemPy
* **Machine Learning:** Scikit-learn, NumPy, Pandas
* **3D Rendering & UI:** Streamlit, py3Dmol, stmol
 
---
 
### 🎯 Educational Impact & Purpose
 
Created as an independent passion project to make abstract organic chemistry and medicinal chemistry concepts intuitive for high school students. The tool is designed for classroom demonstrations and self-paced learning, supporting both Croatian and English chemical nomenclature.
 
---
 
### ⚠️ Disclaimer
 
*This application is developed strictly for educational and research purposes in chemistry and cheminformatics. It does not provide medical advice.*
 
