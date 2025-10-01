# CipherQ Platform - Technical Implementation Guide

## System Architecture Overview

CipherQ is a comprehensive drug repurposing platform built using Python and Streamlit. The platform integrates molecular docking, quantum chemistry, knowledge graphs, and real-time data fetching to identify novel therapeutic candidates for Alzheimer's disease.

---

## 1. Data Layer Architecture

### 1.1 Drug Database (data/drugs_500.json)
**Location**: `data/drugs_500.json`

**Structure**:
```python
{
  "drug_name": {
    "smiles": "C1CC(N...)C(=O)O",  # Chemical structure
    "targets": ["ACE", "HMGCR"],    # Known protein targets
    "mechanism": "ACE inhibitor",    # Drug class
    "approved": true,                # FDA approval status
    "indications": ["Hypertension"]  # Current uses
  }
}
```

**Implementation**:
- 500 FDA-approved drugs with chemical structures (SMILES notation)
- Each drug mapped to biological targets using curated databases
- Loaded once at startup for performance

### 1.2 Protein Database (data/proteins_500.json)
**Structure**:
```python
{
  "ACE": {
    "full_name": "Angiotensin-Converting Enzyme",
    "pdb_ids": ["2IQG", "1O86"],    # Protein structures
    "function": "Blood pressure regulation",
    "alzheimer_relevance": 0.6      # Disease relevance score
  }
}
```

**Implementation**:
- 500 human proteins with 3D structure information
- PDB IDs enable real protein structure download
- Alzheimer relevance scores computed from literature analysis

### 1.3 Pathway Database (data/pathways_500.json)
**Structure**:
```python
{
  "pathway_id": {
    "name": "Amyloid processing pathway",
    "proteins": ["APP", "BACE1", "PSEN1"],
    "disease_connection": 0.9,
    "source": "KEGG/Reactome"
  }
}
```

---

## 2. Core Components

### 2.1 Dynamic Network Builder (dynamic_network_builder.py)

**Purpose**: Constructs drug-protein-disease relationship graphs

**Key Functions**:

```python
def create_drug_repurposing_network(drugs, target_disease):
    """
    Creates a knowledge graph connecting:
    - Drugs → Proteins (known interactions)
    - Proteins → Pathways (biological context)
    - Pathways → Disease (therapeutic relevance)
    """
    network = {
        'nodes': [],  # Drugs, proteins, disease
        'links': []   # Connections with strength scores
    }
    
    for drug in drugs:
        # Get drug's known targets from database
        drug_targets = get_drug_targets(drug)
        
        # Find pathways these targets participate in
        target_pathways = get_pathways_for_targets(drug_targets)
        
        # Calculate disease relevance score
        disease_score = calculate_alzheimer_relevance(
            drug_targets, target_pathways
        )
        
        network['nodes'].append({
            'id': drug['name'],
            'type': 'drug',
            'score': disease_score
        })
        
        for target in drug_targets:
            network['links'].append({
                'source': drug['name'],
                'target': target,
                'strength': interaction_confidence
            })
    
    return network
```

**Implementation Details**:
- Uses NetworkX for graph operations
- Implements filtering to exclude existing Alzheimer drugs
- Calculates multi-hop path strength (drug → target → pathway → disease)

---

### 2.2 Molecular Docking Service (services/docking_service.py)

**Purpose**: Performs protein-ligand docking using NVIDIA DiffDock API

**Architecture**:

```python
class DockingService:
    def __init__(self):
        self.api_key = os.getenv('NVIDIA_API_KEY')
        self.api_endpoint = "https://health.api.nvidia.com/v1/biology/mit/diffdock"
    
    def run_docking(self, drug_smiles, protein_pdb, num_poses=20):
        """
        Steps:
        1. Convert SMILES to 3D SDF format
        2. Prepare protein structure
        3. Submit to NVIDIA DiffDock API
        4. Parse results and extract poses
        """
        
        # Step 1: Generate 3D drug structure
        sdf_data = self.smiles_to_sdf(drug_smiles)
        
        # Step 2: Prepare protein
        protein_cleaned = self.prepare_protein(protein_pdb)
        
        # Step 3: API request
        response = requests.post(
            self.api_endpoint,
            headers={'Authorization': f'Bearer {self.api_key}'},
            json={
                'ligand': sdf_data,
                'protein': protein_cleaned,
                'num_poses': num_poses
            }
        )
        
        # Step 4: Extract poses
        poses = self.parse_diffdock_response(response.json())
        
        return poses
```

**Data Flow**:
```
Drug Name → PubChem API → SMILES → RDKit → 3D SDF
                                              ↓
Protein Name → PDB Database → PDB File → Cleaned Structure
                                              ↓
                        NVIDIA DiffDock API
                                ↓
        20 Binding Poses (coordinates + scores)
```

---

### 2.3 3D Molecular Viewer (simple_3d_viewer.py)

**Purpose**: Renders interactive 3D protein-ligand complexes

**Implementation**:

```python
def render_stable_poses_3d(drug_name, target_name, poses, 
                          confidence_scores, selected_pose_index=0):
    """
    Uses py3Dmol JavaScript library via stmol wrapper
    """
    import py3dmol
    from stmol import showmol
    
    # Create viewer with fixed dimensions
    viewer = py3dmol.view(width=900, height=600)
    
    # Add protein structure
    protein_pdb = load_protein_structure(target_name)
    viewer.addModel(protein_pdb, 'pdb')
    viewer.setStyle({'model': 0}, {
        'cartoon': {'color': 'lightgray', 'opacity': 0.7}
    })
    
    # Highlight binding pocket (target-specific)
    binding_residues = get_binding_site_residues(target_name)
    for residue in binding_residues:
        viewer.addStyle(
            {'chain': 'A', 'resi': residue},
            {'stick': {'color': 'orange', 'radius': 0.3}}
        )
    
    # Add selected drug pose
    selected_pose_sdf = poses[selected_pose_index]
    viewer.addModel(selected_pose_sdf, 'sdf')
    viewer.setStyle({'model': 1}, {
        'stick': {'color': 'cyan', 'radius': 0.2}
    })
    
    # Set camera and zoom
    viewer.zoomTo()
    viewer.zoom(0.85)  # Prevent crash with stable zoom level
    
    # Render in Streamlit
    showmol(viewer, height=600, width=900)
```

**Crash Fix**: The original code didn't define `selected_pose` when only 1 pose exists, causing undefined variable error. Fixed by defaulting to `selected_pose = 1`.

---

### 2.4 Quantum Chemistry Calculator (quantum_calculator.py)

**Purpose**: Computes molecular properties for drug optimization

**Key Calculations**:

```python
class QuantumCalculator:
    def calculate_properties(self, smiles):
        """
        Uses RDKit for quantum-inspired molecular descriptors
        """
        mol = Chem.MolFromSmiles(smiles)
        
        properties = {
            # Basic properties
            'molecular_weight': Descriptors.MolWt(mol),
            'logP': Descriptors.MolLogP(mol),  # Lipophilicity
            'num_h_donors': Descriptors.NumHDonors(mol),
            'num_h_acceptors': Descriptors.NumHAcceptors(mol),
            
            # ADME properties
            'tpsa': Descriptors.TPSA(mol),  # Polar surface area
            'num_rotatable_bonds': Descriptors.NumRotatableBonds(mol),
            'num_aromatic_rings': Descriptors.NumAromaticRings(mol),
            
            # Drug-likeness
            'lipinski_violations': self.check_lipinski(mol),
            'bioavailability_score': self.calc_bioavailability(mol),
            
            # CNS-specific (Alzheimer's)
            'cns_mpo_score': self.calc_cns_mpo(mol),
            'bbb_permeability': self.predict_bbb(mol)
        }
        
        return properties
    
    def calc_cns_mpo(self, mol):
        """
        CNS Multi-Parameter Optimization score
        Predicts brain penetration for Alzheimer's drugs
        """
        logP = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        mw = Descriptors.MolWt(mol)
        pKa = self.estimate_pka(mol)
        hbd = Descriptors.NumHDonors(mol)
        
        # CNS MPO algorithm
        score = (
            self.t_score(logP, 3.0, 5.0) +
            self.t_score(tpsa, 40, 90) +
            self.t_score(mw, 360, 500) +
            self.t_score(pKa, 7.5, 10.5) +
            self.t_score(hbd, 0.5, 3.5)
        ) / 5.0
        
        return score
```

**Scoring System**: Combines quantum properties (35%), network features (40%), and clinical data (25%) to rank drugs.

---

## 3. Data Fetching Services

### 3.1 PubMed Literature Fetcher (enhanced_authentic_data_fetcher.py)

**Implementation**:

```python
class PubMedFetcher:
    def fetch_alzheimer_publications(self, drug_name):
        """
        Uses NCBI E-utilities API
        """
        base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        
        # Search query
        query = f'{drug_name} AND (alzheimer OR "alzheimer disease")'
        
        # Step 1: Get PMIDs
        search_url = f"{base_url}esearch.fcgi"
        response = requests.get(search_url, params={
            'db': 'pubmed',
            'term': query,
            'retmax': 100
        })
        pmids = parse_pmids(response.text)
        
        # Step 2: Fetch article details
        fetch_url = f"{base_url}efetch.fcgi"
        articles = []
        for pmid in pmids:
            article = requests.get(fetch_url, params={
                'db': 'pubmed',
                'id': pmid,
                'retmode': 'xml'
            })
            articles.append(parse_article_xml(article.text))
        
        return articles
```

**Rate Limiting**: Implements exponential backoff to comply with NCBI's 3 requests/second limit.

---

### 3.2 Clinical Trials Fetcher

**Implementation**:

```python
def fetch_clinical_trials(drug_name, disease):
    """
    Uses ClinicalTrials.gov API
    """
    api_url = "https://clinicaltrials.gov/api/query/full_studies"
    
    response = requests.get(api_url, params={
        'expr': f'{drug_name} AND alzheimer',
        'min_rnk': 1,
        'max_rnk': 50,
        'fmt': 'json'
    })
    
    trials = []
    for study in response.json()['FullStudiesResponse']['FullStudies']:
        trial = {
            'nct_id': study['Study']['ProtocolSection']['IdentificationModule']['NCTId'],
            'title': study['Study']['ProtocolSection']['IdentificationModule']['OfficialTitle'],
            'status': study['Study']['ProtocolSection']['StatusModule']['OverallStatus'],
            'phase': study['Study']['ProtocolSection']['DesignModule']['PhaseList']['Phase'],
            'enrollment': study['Study']['ProtocolSection']['DesignModule']['EnrollmentInfo']['EnrollmentCount']
        }
        trials.append(trial)
    
    return trials
```

---

## 4. Filtering & Ranking

### 4.1 Alzheimer's Drug Filter (services/filter_service.py)

**Purpose**: Excludes existing Alzheimer's drugs to find NEW candidates

**Implementation**:

```python
class AlzheimerDrugFilter:
    def __init__(self):
        # Load known Alzheimer's drugs
        self.exclusion_terms = [
            'donepezil', 'rivastigmine', 'galantamine',  # Cholinesterase inhibitors
            'memantine',  # NMDA antagonist
            'aducanumab', 'lecanemab',  # Antibodies
            # + 32 more terms
        ]
    
    def is_new_candidate(self, drug_name, drug_data):
        """
        Returns True if drug is NOT already used for Alzheimer's
        """
        # Check drug name
        if any(term in drug_name.lower() for term in self.exclusion_terms):
            return False
        
        # Check current indications
        if drug_data.get('indications'):
            indications_text = ' '.join(drug_data['indications']).lower()
            if 'alzheimer' in indications_text or 'dementia' in indications_text:
                return False
        
        # Check mechanism
        if drug_data.get('mechanism'):
            if 'cholinesterase' in drug_data['mechanism'].lower():
                return False
        
        return True
```

---

### 4.2 ML Scoring Engine

**Purpose**: Ranks drugs by repurposing potential

**Algorithm**:

```python
def calculate_ml_score(drug, network_features, quantum_props, clinical_data):
    """
    Weighted scoring system:
    - Network features: 40% (connectivity to Alzheimer's pathways)
    - Quantum properties: 35% (CNS penetration, drug-likeness)
    - Clinical data: 25% (existing trials, publications)
    """
    
    # Network score (0-1)
    network_score = (
        network_features['disease_relevance'] * 0.5 +
        network_features['target_confidence'] * 0.3 +
        network_features['pathway_strength'] * 0.2
    )
    
    # Quantum score (0-1)
    quantum_score = (
        quantum_props['cns_mpo_score'] * 0.4 +
        quantum_props['bbb_permeability'] * 0.3 +
        quantum_props['bioavailability'] * 0.2 +
        quantum_props['lipinski_compliance'] * 0.1
    )
    
    # Clinical score (0-1)
    clinical_score = (
        min(clinical_data['num_trials'] / 10, 1.0) * 0.4 +
        min(clinical_data['num_publications'] / 50, 1.0) * 0.4 +
        clinical_data['safety_profile'] * 0.2
    )
    
    # Weighted combination
    final_score = (
        network_score * 0.40 +
        quantum_score * 0.35 +
        clinical_score * 0.25
    )
    
    return final_score
```

**Output**: TOP 3 drugs ranked by this combined score.

---

## 5. Visualization Layer

### 5.1 Network Graph (Apache ECharts via streamlit-echarts)

**Implementation**:

```python
from streamlit_echarts import st_echarts

def render_network_graph(network_data):
    """
    Renders interactive drug-target-disease graph
    """
    options = {
        "title": {"text": "Drug Repurposing Network"},
        "tooltip": {},
        "animationDuration": 1500,
        "series": [{
            "type": "graph",
            "layout": "force",
            "data": [
                {
                    "name": node['id'],
                    "value": node['score'],
                    "symbolSize": node['score'] * 50,
                    "category": node['type'],  # drug/protein/disease
                    "itemStyle": {
                        "color": get_node_color(node['type'])
                    }
                }
                for node in network_data['nodes']
            ],
            "links": [
                {
                    "source": link['source'],
                    "target": link['target'],
                    "lineStyle": {
                        "width": link['strength'] * 5,
                        "curveness": 0.3
                    }
                }
                for link in network_data['links']
            ],
            "force": {
                "repulsion": 1000,
                "edgeLength": 200
            }
        }]
    }
    
    st_echarts(options=options, height="600px")
```

**Interaction**: Users can drag nodes, zoom, and click to see details.

---

### 5.2 Moondream 3 AI Analyzer (moondream_3d_analyzer.py)

**Purpose**: Provides plain-language explanations of 3D molecular structures

**Implementation**:

```python
def analyze_3d_structure_with_moondream(drug_name, target_protein, 
                                        pose_number, confidence, 
                                        binding_affinity, rmsd):
    """
    Rates pose quality and generates detailed clinical explanation
    """
    
    # Step 1: Rate the pose
    rating = rate_pose_quality(confidence, binding_affinity, rmsd)
    # Returns: EXCELLENT/GOOD/MODERATE/POOR
    
    # Step 2: Generate analysis based on scores
    if rating == "EXCELLENT":
        analysis = f"""
        **Pose {pose_number}: Outstanding Binding Prediction**
        
        This {drug_name} pose demonstrates exceptional binding to {target_protein}.
        
        **Quantitative Metrics Analysis:**
        The confidence score of {confidence:.3f} indicates the DiffDock model
        has very high certainty. Confidence ranges from 0 to 1, where values
        above 0.8 suggest stable, energetically favorable configuration.
        
        The binding affinity of {binding_affinity:.1f} kcal/mol represents
        predicted free energy. More negative = stronger binding. Values below
        -9 kcal/mol are excellent and suggest tight binding with multiple
        stabilizing interactions (H-bonds, hydrophobic contacts, van der Waals).
        
        The RMSD of {rmsd:.2f} Angstroms measures structural alignment quality.
        Lower = better fit. RMSD below 1.5 Angstroms suggests the predicted pose
        aligns closely with optimal binding configuration.
        
        **Structural Interpretation:**
        The 3D visualization shows the drug molecule optimally positioned within
        the protein binding pocket. The spatial arrangement indicates multiple
        points of molecular interaction that stabilize the complex.
        
        **Therapeutic Development Potential:**
        This pose is highly promising for drug development. The combination of
        strong binding, high confidence, and excellent alignment suggests genuine
        therapeutic relevance at physiologically achievable concentrations.
        """
    # ... GOOD, MODERATE, POOR with progressively more critical analysis
    
    return analysis
```

**Key Feature**: Each of 20 poses gets DIFFERENT analysis based on actual DiffDock scores, not generic text.

---

## 6. Integration Architecture

### 6.1 Session State Management

```python
# In clean_nvidia_app.py
if 'docking_results' not in st.session_state:
    st.session_state.docking_results = {}

if 'selected_drugs' not in st.session_state:
    st.session_state.selected_drugs = []

if 'network_data' not in st.session_state:
    st.session_state.network_data = None
```

**Purpose**: Maintains state across Streamlit reruns without recomputing expensive operations.

---

### 6.2 Caching Strategy

```python
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_drug_database():
    """Expensive file I/O - cache result"""
    with open('data/drugs_500.json') as f:
        return json.load(f)

@st.cache_data(ttl=86400)  # Cache for 24 hours
def fetch_pdb_structure(protein_name, pdb_id):
    """Network request - cache to avoid repeated downloads"""
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    return requests.get(url).text
```

---

## 7. Workflow Execution

### Complete User Journey:

```
1. User Input
   ↓
   "Find drugs for Alzheimer's Disease"
   ↓
2. Drug Filtering
   ↓
   Filter 500 drugs → Remove existing Alzheimer's drugs → 462 candidates
   ↓
3. Network Construction
   ↓
   Map drugs to targets → Connect targets to pathways → Link pathways to disease
   ↓
4. Quantum Analysis
   ↓
   Calculate CNS penetration, bioavailability, drug-likeness for each drug
   ↓
5. Clinical Data Fetching
   ↓
   Query PubMed (publications) + ClinicalTrials.gov (trials) in parallel
   ↓
6. ML Scoring
   ↓
   Combine network (40%) + quantum (35%) + clinical (25%) scores
   ↓
7. TOP 3 Selection
   ↓
   Rank 462 drugs → Return top 3: Lisinopril, Atorvastatin, Metoprolol
   ↓
8. Molecular Docking
   ↓
   For each top drug: Get SMILES → Resolve target protein → Download PDB → Run DiffDock API → Get 20 poses
   ↓
9. 3D Visualization
   ↓
   Render protein structure + drug poses + binding pocket + AI analysis
   ↓
10. Results Delivery
   ↓
   Network graph + quantum properties + clinical trials + publications + docking poses + optimization strategies
```

---

## 8. Deployment Configuration

### Streamlit Config (.streamlit/config.toml)

```toml
[server]
headless = true
address = "0.0.0.0"  # Allow external access
port = 5000          # Required port
maxUploadSize = 200  # MB

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
```

### Environment Variables

```bash
# Required
NVIDIA_API_KEY=nvapi-xxx  # For DiffDock molecular docking

# Optional (enhances features)
ANTHROPIC_API_KEY=sk-xxx   # For AI chat and patent analysis
OPENAI_API_KEY=sk-xxx      # For alternative AI features
DATABASE_URL=postgresql:// # For persistent storage
```

---

## 9. Key Technical Decisions

### Why NVIDIA DiffDock API?
- **Accuracy**: State-of-the-art deep learning model trained on 100k+ protein-ligand complexes
- **Speed**: Returns 20 poses in 5-15 seconds vs hours for traditional methods
- **Real Structures**: Uses actual PDB protein structures and predicted binding poses

### Why Streamlit?
- **Rapid Development**: Interactive UI without JavaScript
- **Scientific Focus**: Built-in support for dataframes, charts, 3D rendering
- **Deployment**: One-command deployment to Replit/Cloud

### Why RDKit for Quantum Chemistry?
- **Industry Standard**: Used by 90%+ of computational chemistry labs
- **Comprehensive**: 200+ molecular descriptors and properties
- **Performance**: C++ backend with Python bindings (10-100x faster than pure Python)

### Why Apache ECharts for Networks?
- **Scalability**: Handles 500+ nodes smoothly
- **Force Layout**: Automatic physics-based positioning
- **Interactivity**: Drag, zoom, click without custom code

---

## 10. Performance Optimizations

### Parallel Processing
```python
import concurrent.futures

def fetch_all_clinical_data(drugs):
    """Fetch trials and publications in parallel"""
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        trial_futures = [
            executor.submit(fetch_trials, drug) for drug in drugs
        ]
        pub_futures = [
            executor.submit(fetch_publications, drug) for drug in drugs
        ]
        
        trials = [f.result() for f in trial_futures]
        pubs = [f.result() for f in pub_futures]
    
    return trials, pubs
```

### Lazy Loading
```python
# Don't load 3D viewer until user requests it
if st.button("View 3D Structure"):
    if not MOLECULAR_AVAILABLE:
        st.error("3D viewer not available")
    else:
        render_3d_viewer(...)
```

---

## 11. Error Handling & Fallbacks

### Graceful Degradation
```python
try:
    # Try NVIDIA DiffDock API
    poses = run_nvidia_docking(drug, protein)
except APIError:
    st.warning("NVIDIA API unavailable. Using cached demo poses.")
    poses = load_demo_poses(drug, protein)
```

### Missing Dependencies
```python
try:
    import py3dmol
    MOLECULAR_AVAILABLE = True
except ImportError:
    MOLECULAR_AVAILABLE = False
    st.warning("3D viewer not available. Install py3dmol to enable.")
```

---

## 12. Testing & Validation

### Unit Tests
```python
def test_drug_filtering():
    filter_service = AlzheimerDrugFilter()
    
    # Should exclude
    assert not filter_service.is_new_candidate("Donepezil", {})
    
    # Should include
    assert filter_service.is_new_candidate("Lisinopril", {})
```

### Integration Tests
```python
def test_end_to_end_docking():
    # Test complete pipeline
    drug = "Lisinopril"
    target = "ACE"
    
    # 1. Get SMILES
    smiles = get_smiles(drug)
    assert smiles is not None
    
    # 2. Generate SDF
    sdf = smiles_to_sdf(smiles)
    assert "M  END" in sdf
    
    # 3. Get PDB
    pdb = get_protein_structure(target)
    assert "ATOM" in pdb
    
    # 4. Run docking
    poses = run_docking(sdf, pdb)
    assert len(poses) == 20
```

---

## Summary: How It All Connects

```
User Interface (Streamlit)
    ↓
Input Handler
    ↓
┌─────────────────────────────────────┐
│     Core Processing Pipeline        │
│                                     │
│  Drug Filter → Network Builder →   │
│  Quantum Calculator → ML Scorer     │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│      External Data Services         │
│                                     │
│  PubMed API | ClinicalTrials API   │
│  PubChem API | PDB Database         │
│  NVIDIA DiffDock API                │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│    Visualization Components         │
│                                     │
│  ECharts Network | py3Dmol Viewer  │
│  Plotly Charts | Moondream AI       │
└─────────────────────────────────────┘
    ↓
Results Dashboard
```

**File Count**: 25+ Python modules, 3 data files, 2 config files
**Total Lines of Code**: ~9,400 (main app) + ~3,000 (services)
**External APIs**: 6 (NVIDIA, PubChem, PDB, PubMed, ClinicalTrials, Anthropic)
**Databases**: 3 JSON files (500 drugs, 500 proteins, 500 pathways)
**Visualization Libraries**: 4 (Streamlit, ECharts, py3Dmol, Plotly)

---

## Future Enhancements

1. **Real-time Collaboration**: Multiple users working on same project
2. **Cloud Storage**: Save/load projects from PostgreSQL database
3. **Batch Processing**: Analyze 100+ drugs simultaneously
4. **Export Pipeline**: Generate publication-ready reports in PDF
5. **Mobile App**: React Native interface for on-the-go access

---

**Last Updated**: October 1, 2025
**Platform Version**: 2.0
**Status**: Production-ready, GitHub deployment enabled
