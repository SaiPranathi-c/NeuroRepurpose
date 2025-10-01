"""
Fetch Drug Target Proteins
Extract unique targets from 500-drug dataset and fetch their protein data + PDB structures
"""

import json
import requests
import time
import logging
from pathlib import Path
from typing import List, Dict, Set

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")

def get_unique_targets_from_drugs() -> Set[str]:
    """Extract unique protein targets from 500-drug dataset"""
    drugs_file = DATA_DIR / "drugs_500.json"
    
    with open(drugs_file, 'r') as f:
        drugs = json.load(f)
    
    targets = set()
    for drug in drugs:
        target = drug.get('target', '')
        if target and target not in ['', 'DNA', 'RNA', 'CELL_WALL', 'CELL_MEMBRANE', 'OSMOTIC', 'SURFACTANT', 'PHOSPHATE', 'BILE_ACIDS', 'MUCOLYTIC', 'ENS']:
            # Skip non-protein targets
            targets.add(target)
    
    logger.info(f"Found {len(targets)} unique drug targets")
    return targets

def fetch_protein_for_target(gene_symbol: str) -> Dict:
    """Fetch protein data for a given gene symbol from UniProt"""
    try:
        # Search UniProt for gene symbol
        search_url = "https://rest.uniprot.org/uniprotkb/search"
        params = {
            "query": f"(gene:{gene_symbol}) AND (organism_id:9606) AND (reviewed:true)",
            "format": "json",
            "size": 1
        }
        
        response = requests.get(search_url, params=params, timeout=15)
        if response.status_code != 200:
            logger.warning(f"UniProt search failed for {gene_symbol}")
            return None
        
        results = response.json().get('results', [])
        if not results:
            logger.warning(f"No UniProt results for {gene_symbol}")
            return None
        
        protein = results[0]
        uniprot_id = protein.get('primaryAccession', '')
        protein_name = protein.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', gene_symbol)
        
        # Get PDB structures
        pdb_ids = []
        for ref in protein.get('uniProtKBCrossReferences', []):
            if ref.get('database') == 'PDB':
                pdb_ids.append(ref.get('id', ''))
        
        return {
            'gene_name': gene_symbol,
            'uniprot_id': uniprot_id,
            'name': protein_name,
            'organism': 'Homo sapiens',
            'pdb_ids': pdb_ids[:10],  # Keep top 10 PDB structures
            'source': 'uniprot'
        }
        
    except Exception as e:
        logger.error(f"Error fetching protein for {gene_symbol}: {e}")
        return None

def fetch_all_drug_target_proteins():
    """Fetch protein data for all drug targets"""
    logger.info("🧬 Fetching drug target proteins...")
    
    # Get unique targets from drugs
    targets = get_unique_targets_from_drugs()
    logger.info(f"Processing {len(targets)} drug targets")
    
    target_proteins = []
    failed_targets = []
    
    for i, target in enumerate(sorted(targets)):
        logger.info(f"[{i+1}/{len(targets)}] Fetching {target}...")
        
        protein_data = fetch_protein_for_target(target)
        
        if protein_data:
            target_proteins.append(protein_data)
            pdb_count = len(protein_data.get('pdb_ids', []))
            logger.info(f"  ✅ {target}: {protein_data.get('name')} ({pdb_count} PDB structures)")
        else:
            failed_targets.append(target)
            logger.warning(f"  ❌ {target}: Failed to fetch")
        
        # Rate limiting
        time.sleep(0.3)
    
    # Save to JSON
    output_file = DATA_DIR / "drug_target_proteins.json"
    with open(output_file, 'w') as f:
        json.dump(target_proteins, f, indent=2)
    
    logger.info(f"\n✅ Successfully fetched {len(target_proteins)} drug target proteins")
    logger.info(f"💾 Saved to {output_file}")
    
    if failed_targets:
        logger.warning(f"\n⚠️  Failed to fetch {len(failed_targets)} targets:")
        for target in failed_targets[:10]:
            logger.warning(f"  - {target}")
    
    return target_proteins

if __name__ == "__main__":
    proteins = fetch_all_drug_target_proteins()
    logger.info(f"\n📊 Final: {len(proteins)} drug target proteins ready!")
