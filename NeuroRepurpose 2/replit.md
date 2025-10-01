# Overview

CipherQ Repurpose is a comprehensive drug repurposing platform focused on Alzheimer's disease treatment discovery. The system integrates multiple data sources, machine learning algorithms, and visualization tools to identify potential therapeutic candidates from existing approved drugs. The platform combines real-time data fetching from biomedical APIs, quantum chemistry calculations, knowledge graph construction, and molecular docking simulations to provide evidence-based drug repurposing recommendations.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit-based web application with interactive dashboards
- **Visualization Components**: 
  - Apache ECharts for network graphs showing drug-protein-pathway relationships
  - Plotly for statistical charts and molecular property analysis
  - py3Dmol/stmol for 3D molecular structure visualization
  - Interactive network graphs for BioCypher knowledge representation

## Backend Architecture
- **Data Pipeline**: Sequential workflow architecture (Project Input → BioCypher → Quantum → DiffDock)
- **Database Layer**: PostgreSQL with real-time data management through RealTimeDatabase class
- **API Integration Layer**: Multiple fetchers for external biomedical data sources
- **ML Scoring Engine**: Real-time machine learning models for drug ranking and optimization
- **Knowledge Graph**: BioCypher network construction linking drugs, proteins, pathways, and diseases

## Data Processing Components
- **Real-time Data Fetching**: Orchestrated collection from PubMed, ClinicalTrials.gov, ChEMBL, and DrugBank
- **Quantum Chemistry Calculator**: RDKit-based molecular property computation with dynamic SMILES structure analysis
- **BioCypher Builder**: Comprehensive relationship mapping between biomedical entities
- **ML Scoring System**: Multi-feature scoring combining quantum properties (35%), network features (40%), and clinical data (25%)

## Molecular Analysis Pipeline
- **3D Visualization**: Advanced molecular structure rendering with protein-drug interaction modeling
- **Molecular Docking**: Local DiffDock integration for binding pose prediction
- **Property Analysis**: ADME, physicochemical, and CNS optimization parameter calculation
- **Mechanism Analysis**: Literature-based molecular mechanism extraction and analysis

## Data Storage Architecture
- **Primary Database**: PostgreSQL with tables for drugs, clinical trials, publications, proteins, pathways, and relationships
- **Caching Strategy**: Static drug tables combined with real-time API data fetching
- **Data Synchronization**: Scheduled updates for different data types (publications: 6hrs, trials: 12hrs, molecular: 1day)

# External Dependencies

## APIs and Data Sources
- **PubMed/NCBI**: Publications and biomedical literature (eutils API)
- **ClinicalTrials.gov**: Clinical trial data and study information
- **ChEMBL**: Chemical and bioactivity data from EBI
- **DrugBank**: Comprehensive drug information database
- **KEGG**: Pathway and molecular interaction data
- **Reactome**: Biological pathway database
- **WikiPathways**: Community-curated pathway information
- **RCSB PDB**: Protein structure data for molecular docking
- **PubChem**: Chemical structure and property data

## Machine Learning and Scientific Computing
- **RDKit**: Molecular informatics and quantum chemistry calculations
- **scikit-learn**: Machine learning models for drug scoring and optimization
- **NetworkX**: Graph analysis for BioCypher knowledge networks
- **NumPy/Pandas**: Data manipulation and numerical computing

## Visualization and UI Libraries
- **Streamlit**: Primary web application framework
- **streamlit-echarts**: Apache ECharts integration for network visualization
- **Plotly**: Interactive statistical and molecular property charts
- **py3Dmol**: 3D molecular structure visualization
- **stmol**: Streamlit molecular visualization component

## Optional Integrations
- **NVIDIA BioNeMo**: Advanced AI drug discovery platform (API-based)
- **DiffDock**: Molecular docking simulations (local implementation available)
- **PyTorch**: Deep learning framework for advanced ML models (optional)

## Database Infrastructure
- **PostgreSQL**: Primary database system
- **psycopg2**: PostgreSQL adapter for Python
- **SQLAlchemy**: Database ORM for pandas integration (optional)

## Development and Deployment
- **Environment Variables**: DATABASE_URL for PostgreSQL connection, NVIDIA_API_KEY for BioNeMo services
- **Logging**: Comprehensive logging system for debugging and monitoring
- **Error Handling**: Robust fallback mechanisms for API failures and missing dependencies

# Local Deployment Instructions

CipherQ Repurpose can be deployed locally for development or private use. The platform is optimized to work with minimal configuration.

## Quick Start (Local Deployment)

### Prerequisites
- Python 3.11 or higher
- Git (for cloning the repository)
- 8GB+ RAM recommended for molecular calculations

### Step 1: Setup Environment
```bash
# Clone the repository
git clone <repository-url>
cd cipherq-repurpose

# Run automatic setup
python local_setup.py
```

This creates:
- Local directories (cache/, logs/, output/, pdb_cache/)
- `.env` file with default configuration
- `local_requirements.txt` with all dependencies

### Step 2: Install Dependencies
```bash
# Install all required packages
pip install -r local_requirements.txt

# Or install manually with setup script
python local_setup.py install
```

### Step 3: Configure API Keys (Optional)
Edit the generated `.env` file:
```bash
# Optional API keys for enhanced features
NVIDIA_API_KEY=your_nvidia_api_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here  
OPENAI_API_KEY=your_openai_key_here

# Local database (SQLite fallback)
DATABASE_URL=sqlite:///local_cipherq.db
```

### Step 4: Launch Application
```bash
# Start the Streamlit server
streamlit run clean_nvidia_app.py --server.port 5000

# Access at: http://localhost:5000
```

## Local Features Available

### ✅ Core Functionality (No API Keys Required)
- **Drug Repurposing Analysis**: Complete pipeline for identifying therapeutic candidates
- **Network Visualization**: Drug-protein-pathway relationship mapping
- **Quantum Chemistry**: Molecular property calculations using RDKit
- **3D Molecular Visualization**: Interactive protein and drug structure viewing
- **Evidence Graph Building**: BioCypher knowledge graph construction
- **Publication Analysis**: PubMed literature mining and analysis

### ⚠️ Enhanced Features (Requires API Keys)
- **NVIDIA BioNeMo Integration**: Advanced AI drug discovery (NVIDIA_API_KEY)
- **Real-time Recommendations**: AI-powered drug suggestions (ANTHROPIC_API_KEY)
- **Advanced Chat Interface**: Semantic search and reasoning (ANTHROPIC_API_KEY)

## Local Configuration

### Streamlit Configuration (`.streamlit/config.toml`)
The platform includes optimized configuration for local deployment:
```toml
[server]
headless = true
address = "0.0.0.0"  # Allows network access
port = 5000
maxUploadSize = 200

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
```

### Environment Variables (`.env`)
```bash
# Database configuration
DATABASE_URL=sqlite:///local_cipherq.db

# API keys (optional)
NVIDIA_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here

# Local paths
OUTPUT_DIR=./output
CACHE_DIR=./cache
PDB_CACHE_DIR=./pdb_cache

# Debug settings
DEBUG_MODE=true
LOG_LEVEL=INFO
```

## Troubleshooting Local Deployment

### Check Dependencies
```bash
# Verify all packages are installed
python local_setup.py check
```

### Common Issues
1. **RDKit Installation**: Use `conda install rdkit` if pip installation fails
2. **Memory Issues**: Ensure 8GB+ RAM for molecular calculations
3. **Port Conflicts**: Change port in `.streamlit/config.toml` if needed
4. **API Limits**: Features gracefully degrade without API keys

### Log Files
- Application logs: `./logs/`
- Error debugging: Check Streamlit console output
- Network issues: Verify firewall settings for port 5000

## Deployment Architecture (Local)

### File Structure
```
cipherq-repurpose/
├── clean_nvidia_app.py          # Main Streamlit application
├── local_setup.py               # Local deployment utilities
├── local_requirements.txt       # Generated dependencies
├── .env                        # Environment configuration
├── .streamlit/config.toml      # Streamlit configuration
├── cache/                      # Local data cache
├── logs/                       # Application logs
├── output/                     # Generated results
└── pdb_cache/                  # Protein structure cache
```

### Performance Optimization
- **Caching**: Aggressive caching for molecular data and API responses
- **Lazy Loading**: Optional dependencies loaded on demand
- **Fallback Systems**: Graceful degradation when APIs unavailable
- **Local Storage**: SQLite database for persistence without PostgreSQL

## Network Deployment

To make the application accessible on your local network:

1. **Configure Firewall**: Allow port 5000
2. **Update Config**: Ensure `address = "0.0.0.0"` in config.toml
3. **Access**: Use `http://YOUR_IP_ADDRESS:5000` from other devices

## Production Considerations

For production deployment:
- Use PostgreSQL instead of SQLite
- Set up proper SSL/TLS certificates  
- Configure environment variables securely
- Monitor resource usage and scaling needs
- Regular backups of data and configuration

The platform is designed to be lightweight and self-contained for easy local deployment while maintaining full functionality.