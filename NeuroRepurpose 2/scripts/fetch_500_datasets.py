"""
Fetch 500 Drugs, 500 Proteins, and 500 Pathways
Saves data to JSON files for platform use (no database)
"""

import requests
import json
import time
import logging
from pathlib import Path
from typing import List, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

class BiomedicalDataFetcher:
    """Fetch large-scale biomedical datasets from public APIs"""
    
    def __init__(self):
        self.chembl_base = "https://www.ebi.ac.uk/chembl/api/data"
        self.uniprot_base = "https://rest.uniprot.org/uniprotkb"
        self.reactome_base = "https://reactome.org/ContentService/data"
        self.kegg_base = "https://rest.kegg.jp"
        
    def fetch_500_drugs(self) -> List[Dict]:
        """Fetch 500 FDA-approved drugs with targets and mechanisms"""
        logger.info("📊 Fetching 500 FDA-approved drugs from ChEMBL...")
        
        drugs = []
        
        try:
            # Query ChEMBL for FDA-approved drugs
            url = f"{self.chembl_base}/molecule.json"
            params = {
                "max_phase": 4,  # FDA approved drugs
                "limit": 500,
                "offset": 0
            }
            
            response = requests.get(url, params=params, timeout=30)
            if response.status_code != 200:
                logger.error(f"ChEMBL API error: {response.status_code}")
                return []
            
            molecules = response.json().get('molecules', [])
            
            for i, mol in enumerate(molecules[:500]):
                drug = {
                    'chembl_id': mol.get('molecule_chembl_id', ''),
                    'name': mol.get('pref_name', f"Drug_{i+1}"),
                    'synonyms': mol.get('molecule_synonyms', []),
                    'smiles': mol.get('molecule_structures', {}).get('canonical_smiles', ''),
                    'molecular_weight': mol.get('molecule_properties', {}).get('full_mwt', 0),
                    'max_phase': mol.get('max_phase', 0),
                    'first_approval': mol.get('first_approval', ''),
                    'indication_class': mol.get('indication_class', ''),
                    'source': 'chembl'
                }
                
                drugs.append(drug)
                
                if (i + 1) % 50 == 0:
                    logger.info(f"  ✓ Fetched {i+1} drugs...")
            
            logger.info(f"✅ Successfully fetched {len(drugs)} drugs")
            
            # Save to JSON
            output_file = DATA_DIR / "drugs_500.json"
            with open(output_file, 'w') as f:
                json.dump(drugs, f, indent=2)
            logger.info(f"💾 Saved to {output_file}")
            
            return drugs
            
        except Exception as e:
            logger.error(f"Error fetching drugs: {e}")
            return []
    
    def fetch_500_proteins(self) -> List[Dict]:
        """Fetch 500 human proteins with PDB structures"""
        logger.info("📊 Fetching 500 human proteins from UniProt...")
        
        proteins = []
        
        try:
            # Query UniProt for human proteins with PDB structures
            url = f"{self.uniprot_base}/search"
            params = {
                "query": "organism_id:9606 AND (reviewed:true) AND (structure_3d:true)",
                "format": "json",
                "size": 500
            }
            
            response = requests.get(url, params=params, timeout=30)
            if response.status_code != 200:
                logger.error(f"UniProt API error: {response.status_code}")
                return []
            
            results = response.json().get('results', [])
            
            for i, protein in enumerate(results[:500]):
                protein_data = {
                    'uniprot_id': protein.get('primaryAccession', ''),
                    'name': protein.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', f"Protein_{i+1}"),
                    'gene_name': protein.get('genes', [{}])[0].get('geneName', {}).get('value', '') if protein.get('genes') else '',
                    'organism': 'Homo sapiens',
                    'function': protein.get('comments', [{}])[0].get('texts', [{}])[0].get('value', '') if protein.get('comments') else '',
                    'pdb_ids': [ref.get('id', '') for ref in protein.get('uniProtKBCrossReferences', []) if ref.get('database') == 'PDB'][:5],
                    'source': 'uniprot'
                }
                
                proteins.append(protein_data)
                
                if (i + 1) % 50 == 0:
                    logger.info(f"  ✓ Fetched {i+1} proteins...")
            
            logger.info(f"✅ Successfully fetched {len(proteins)} proteins")
            
            # Save to JSON
            output_file = DATA_DIR / "proteins_500.json"
            with open(output_file, 'w') as f:
                json.dump(proteins, f, indent=2)
            logger.info(f"💾 Saved to {output_file}")
            
            return proteins
            
        except Exception as e:
            logger.error(f"Error fetching proteins: {e}")
            return []
    
    def fetch_500_pathways(self) -> List[Dict]:
        """Fetch 500 biological pathways from Reactome and KEGG"""
        logger.info("📊 Fetching 500 biological pathways from Reactome...")
        
        pathways = []
        
        try:
            # Get human pathways from Reactome
            url = f"{self.reactome_base}/pathways/low/diagram/entity/R-HSA-1640170"
            
            # Fetch top-level pathways
            top_level_url = f"{self.reactome_base}/pathways/top/9606"  # Homo sapiens
            
            response = requests.get(top_level_url, timeout=30)
            if response.status_code != 200:
                logger.error(f"Reactome API error: {response.status_code}")
                # Fallback to KEGG
                return self._fetch_kegg_pathways()
            
            top_pathways = response.json()
            
            # Expand each top-level pathway to get sub-pathways
            for i, pathway in enumerate(top_pathways[:100]):  # Start with top 100
                pathway_data = {
                    'pathway_id': pathway.get('stId', ''),
                    'name': pathway.get('displayName', ''),
                    'type': pathway.get('type', ''),
                    'species': 'Homo sapiens',
                    'has_diagram': pathway.get('hasDiagram', False),
                    'source': 'reactome'
                }
                
                pathways.append(pathway_data)
                
                # Get sub-pathways
                if len(pathways) < 500:
                    sub_pathways = self._get_reactome_subpathways(pathway.get('stId', ''))
                    pathways.extend(sub_pathways[:min(5, 500 - len(pathways))])
                
                if len(pathways) >= 500:
                    break
                
                if (i + 1) % 20 == 0:
                    logger.info(f"  ✓ Fetched {len(pathways)} pathways...")
                
                time.sleep(0.2)  # Rate limiting
            
            logger.info(f"✅ Successfully fetched {len(pathways)} pathways")
            
            # Save to JSON
            output_file = DATA_DIR / "pathways_500.json"
            with open(output_file, 'w') as f:
                json.dump(pathways[:500], f, indent=2)
            logger.info(f"💾 Saved to {output_file}")
            
            return pathways[:500]
            
        except Exception as e:
            logger.error(f"Error fetching pathways: {e}")
            return []
    
    def _get_reactome_subpathways(self, pathway_id: str) -> List[Dict]:
        """Get sub-pathways for a given pathway"""
        try:
            url = f"{self.reactome_base}/pathway/{pathway_id}/containedEvents"
            response = requests.get(url, timeout=10)
            
            if response.status_code != 200:
                return []
            
            events = response.json()
            sub_pathways = []
            
            for event in events:
                if event.get('schemaClass') == 'Pathway':
                    sub_pathways.append({
                        'pathway_id': event.get('stId', ''),
                        'name': event.get('displayName', ''),
                        'type': 'Pathway',
                        'species': 'Homo sapiens',
                        'source': 'reactome'
                    })
            
            return sub_pathways
            
        except:
            return []
    
    def _fetch_kegg_pathways(self) -> List[Dict]:
        """Fallback: Fetch pathways from KEGG"""
        logger.info("Fetching pathways from KEGG (fallback)...")
        
        pathways = []
        
        try:
            # Get list of human pathways
            url = f"{self.kegg_base}/list/pathway/hsa"
            response = requests.get(url, timeout=30)
            
            if response.status_code != 200:
                return []
            
            lines = response.text.strip().split('\n')
            
            for i, line in enumerate(lines[:500]):
                parts = line.split('\t')
                if len(parts) >= 2:
                    pathways.append({
                        'pathway_id': parts[0],
                        'name': parts[1],
                        'type': 'Metabolic',
                        'species': 'Homo sapiens',
                        'source': 'kegg'
                    })
            
            return pathways
            
        except Exception as e:
            logger.error(f"KEGG fallback error: {e}")
            return []
    
    def fetch_all_datasets(self):
        """Fetch all 500 datasets and save to files"""
        logger.info("🚀 Starting comprehensive biomedical data fetch...")
        logger.info("=" * 60)
        
        # Fetch drugs
        drugs = self.fetch_500_drugs()
        logger.info(f"✅ Drugs: {len(drugs)}/500")
        logger.info("-" * 60)
        
        time.sleep(1)  # Rate limiting between API calls
        
        # Fetch proteins
        proteins = self.fetch_500_proteins()
        logger.info(f"✅ Proteins: {len(proteins)}/500")
        logger.info("-" * 60)
        
        time.sleep(1)
        
        # Fetch pathways
        pathways = self.fetch_500_pathways()
        logger.info(f"✅ Pathways: {len(pathways)}/500")
        logger.info("=" * 60)
        
        # Summary
        logger.info("\n📊 DATASET SUMMARY:")
        logger.info(f"  • Drugs: {len(drugs)} saved to data/drugs_500.json")
        logger.info(f"  • Proteins: {len(proteins)} saved to data/proteins_500.json")
        logger.info(f"  • Pathways: {len(pathways)} saved to data/pathways_500.json")
        logger.info("\n✅ All datasets ready for use in the platform!")

if __name__ == "__main__":
    fetcher = BiomedicalDataFetcher()
    fetcher.fetch_all_datasets()
