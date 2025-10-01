# CipherQ Drug Repurposing Platform

A comprehensive AI-powered drug repurposing platform for Alzheimer's disease research, featuring real-time molecular docking, interactive 3D visualization, and AI vision analysis.

![Platform Status](https://img.shields.io/badge/status-active-success)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## 🎯 Overview

CipherQ combines cutting-edge AI, molecular dynamics, and biomedical data integration to identify potential therapeutic candidates from existing FDA-approved drugs. The platform performs:

- **Dynamic Drug-Target Resolution** - Automatically identifies protein targets using ChEMBL and DrugBank APIs
- **Real Molecular Docking** - NVIDIA BioNeMo DiffDock integration for authentic binding predictions
- **3D Visualization** - Interactive protein-ligand complexes with py3Dmol
- **AI Vision Analysis** - Moondream 3 interprets 3D structures and explains binding interactions
- **Evidence-Based Ranking** - ML scoring combining quantum properties, network features, and clinical data

## ✨ Key Features

### 🧬 Molecular Analysis
- **500 FDA-approved drugs** with therapeutic targets and SMILES structures
- **500 protein targets** from UniProt with PDB structures
- **500 biological pathways** from KEGG/Reactome/WikiPathways
- **135 drug-specific targets** with validated PDB structures for docking

### 🔬 Real-Time Docking
- NVIDIA BioNeMo DiffDock API integration
- Generates 20 binding poses per drug-target pair
- Calculates binding affinities, confidence scores, and RMSD values
- Automatic PDB structure fetching from RCSB

### 🤖 AI-Powered Insights
- **Moondream 3** vision model analyzes 3D molecular structures
- Rates each pose (EXCELLENT/GOOD/MODERATE/POOR) based on:
  - Confidence score (0-1)
  - Binding affinity (kcal/mol)
  - RMSD alignment quality (Å)
- Natural language explanations of drug-protein interactions

### 📊 Data Integration
- PubMed literature mining
- ClinicalTrials.gov trial data
- Real-time API fetching with fallback mechanisms
- BioCypher knowledge graph construction

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- 8GB+ RAM (for molecular calculations)
- NVIDIA API key (for molecular docking)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/cipherq-repurpose.git
cd cipherq-repurpose
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**

Create a `.env` file in the project root:

```bash
# Required: NVIDIA BioNeMo API
NVIDIA_API_KEY=your_nvidia_api_key_here

# Optional: Enhanced AI features
ANTHROPIC_API_KEY=your_anthropic_key_here
OPENAI_API_KEY=your_openai_key_here

# Database (optional - uses SQLite by default)
DATABASE_URL=postgresql://user:pass@host:5432/dbname
```

**Get NVIDIA API Key:**
1. Visit [NVIDIA NGC](https://ngc.nvidia.com/)
2. Create free account
3. Go to API Keys section
4. Generate new API key for BioNeMo services

4. **Configure Streamlit**

The `.streamlit/config.toml` is already set up. No changes needed.

5. **Run the application**
```bash
streamlit run clean_nvidia_app.py --server.port 5000
```

6. **Access the platform**
```
http://localhost:5000
```

## 📁 Project Structure

```
cipherq-repurpose/
├── clean_nvidia_app.py              # Main Streamlit application
├── data/
│   ├── drugs_500.json              # 500 FDA-approved drugs with targets
│   ├── proteins_500.json           # 500 protein targets from UniProt
│   ├── pathways_500.json           # 500 biological pathways
│   ├── drug_target_proteins.json   # 135 therapeutic targets with PDBs
│   └── drugs_cache.json            # Dynamic resolution cache
├── services/
│   ├── dynamic_target_resolver.py  # ChEMBL/DrugBank target resolution
│   ├── docking_service.py          # NVIDIA DiffDock integration
│   └── filter_service.py           # Alzheimer's drug filtering
├── scripts/
│   ├── fetch_500_datasets.py       # Dataset generation scripts
│   └── fetch_drug_target_proteins.py
├── simple_3d_viewer.py             # py3Dmol 3D visualization
├── moondream_3d_analyzer.py        # AI vision analysis
├── dynamic_network_builder.py      # BioCypher network construction
├── nvidia_bionemo_integration.py   # NVIDIA API client
├── .streamlit/
│   └── config.toml                 # Streamlit configuration
└── requirements.txt                # Python dependencies
```

## 🔧 Configuration

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `NVIDIA_API_KEY` | ✅ Yes | NVIDIA BioNeMo DiffDock API key |
| `ANTHROPIC_API_KEY` | ❌ Optional | Enhanced chatbot reasoning |
| `OPENAI_API_KEY` | ❌ Optional | Advanced recommendations |
| `DATABASE_URL` | ❌ Optional | PostgreSQL connection (defaults to SQLite) |

### Streamlit Settings

Default configuration in `.streamlit/config.toml`:
- Server port: 5000
- Max upload size: 200MB
- Theme: Light with primary color #1f77b4

## 💡 Usage Guide

### 1. Drug Repurposing Analysis

1. Enter therapeutic area (e.g., "cardiovascular", "diabetes")
2. Platform identifies TOP 3 NEW repurposing candidates
3. Filters out existing Alzheimer's drugs automatically
4. Shows interactive network graph of drug-target-disease connections

### 2. Molecular Docking

1. Select a recommended drug
2. Platform automatically:
   - Resolves target protein (ChEMBL → Dataset → Fallback)
   - Fetches PDB structure from RCSB
   - Gets drug SMILES from PubChem
   - Runs NVIDIA DiffDock molecular docking
3. View 20 binding poses with scores

### 3. 3D Visualization & AI Analysis

For each pose:
- **Interactive 3D viewer** shows protein (blue) + ligand (colored)
- **Moondream 3 AI** analyzes the structure and provides:
  - Quality rating (🌟 EXCELLENT to ❌ POOR)
  - Confidence, affinity, and RMSD scores
  - Natural language explanation
  - Therapeutic potential rating (⭐⭐⭐⭐⭐)

### 4. Evidence Gathering

- Real-time PubMed literature search
- ClinicalTrials.gov trial data
- Alzheimer's-specific filtering strategies
- Patent landscape analysis

## 🧪 Example Workflow

```python
# 1. User inputs: "diabetes"
# 
# 2. System identifies:
#    - Metformin → AMPK (AMP-activated protein kinase)
#    - Insulin → Insulin receptor
#    - (Excludes: Donepezil - existing AD drug)
#
# 3. For Metformin:
#    - Fetches PDB 4CFE for AMPK
#    - Gets SMILES: CN(C)C(=N)N=C(N)N
#    - Runs DiffDock → 20 poses
#
# 4. Pose 1 results:
#    - Confidence: 0.942
#    - Binding affinity: -9.3 kcal/mol
#    - RMSD: 1.2 Å
#    - AI Rating: 🌟 EXCELLENT
#    - Analysis: "Outstanding binding... highly promising ⭐⭐⭐⭐⭐"
```

## 📊 Data Sources

| Source | Purpose | Update Frequency |
|--------|---------|------------------|
| ChEMBL | Drug-target mappings | Real-time API |
| DrugBank | Drug information | Real-time API |
| UniProt | Protein sequences | Real-time API |
| RCSB PDB | Protein structures | Real-time API |
| PubChem | Chemical structures (SMILES) | Real-time API |
| PubMed | Scientific literature | Real-time API |
| ClinicalTrials.gov | Clinical trial data | Real-time API |
| KEGG/Reactome | Pathway data | Cached (500 entries) |

## 🔬 Technologies

### Core Stack
- **Streamlit** - Web application framework
- **RDKit** - Molecular informatics and quantum chemistry
- **py3Dmol** - 3D molecular visualization
- **NetworkX** - Graph analysis for BioCypher networks

### AI/ML
- **NVIDIA BioNeMo DiffDock** - Molecular docking
- **Moondream 3** - Vision language model (9B MoE, 2B active)
- **Anthropic Claude** - Advanced reasoning (optional)
- **scikit-learn** - ML scoring models

### APIs
- **ChEMBL REST API** - Drug-target data
- **DrugBank API** - Drug information
- **NCBI E-utilities** - PubMed/PubChem
- **RCSB PDB** - Protein structures

## 🚦 System Requirements

### Minimum
- CPU: 4 cores
- RAM: 8GB
- Storage: 2GB
- Network: Stable internet for APIs

### Recommended
- CPU: 8+ cores
- RAM: 16GB
- Storage: 5GB
- Network: High-speed internet

## 🐛 Troubleshooting

### Common Issues

**1. NVIDIA API Key Invalid**
```
ERROR: Authentication failed - invalid NVIDIA_API_KEY
```
Solution: Verify your API key at https://ngc.nvidia.com/

**2. RDKit Import Error**
```
ImportError: No module named 'rdkit'
```
Solution: `conda install -c conda-forge rdkit` (RDKit requires conda)

**3. Port Already in Use**
```
Port 5000 is already in use
```
Solution: `streamlit run clean_nvidia_app.py --server.port 5001`

**4. 3D Viewer Crashes on Zoom**
```
3D visualization blank after zoom
```
Solution: Refresh the page. The viewer auto-recovers.

**5. No Docking Results**
```
No SMILES found for <drug>
```
Solution: Drug dataset lacks SMILES. Platform will try PubChem fallback automatically.

## 📈 Performance

- **Drug-target resolution**: < 2 seconds (with cache)
- **Molecular docking**: 5-10 seconds per drug
- **3D visualization**: Instant rendering
- **AI analysis**: < 1 second per pose
- **Network graph**: Handles 100+ nodes smoothly

## 🔒 Security

- API keys stored in `.env` (not committed to Git)
- No hardcoded credentials
- Secure HTTPS API calls
- Environment-based configuration

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **NVIDIA BioNeMo** - Molecular docking API
- **Moondream AI** - Vision language model
- **ChEMBL/DrugBank** - Drug-target databases
- **RCSB PDB** - Protein structure repository
- **Streamlit** - Web framework

## 📧 Support

For issues, questions, or collaborations:
- Open an issue on GitHub
- Email: support@cipherq.ai (replace with actual email)

## 🔬 Citation

If you use CipherQ in your research, please cite:

```bibtex
@software{cipherq2025,
  title = {CipherQ: AI-Powered Drug Repurposing Platform for Alzheimer's Disease},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/cipherq-repurpose}
}
```

---

**Built with ❤️ for drug discovery and Alzheimer's research**

*Last updated: September 2025*
