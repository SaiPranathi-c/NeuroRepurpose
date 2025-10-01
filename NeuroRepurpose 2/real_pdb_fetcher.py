#!/usr/bin/env python3
"""
Real PDB Protein Structure Fetcher
Fetches authentic protein structures from RCSB Protein Data Bank
"""

import streamlit as st
import requests
import logging
from typing import Dict, List, Optional, Tuple
import json
import time
from datetime import datetime, timedelta
import os
import gzip
import hashlib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealPDBFetcher:
    """
    Real-time protein structure fetcher from RCSB Protein Data Bank
    """
    
    def __init__(self):
        self.rcsb_base_url = "https://files.rcsb.org/download"
        self.rcsb_search_url = "https://search.rcsb.org/rcsbsearch/v2/query"
        self.rcsb_rest_url = "https://data.rcsb.org/rest/v1/core"
        
        # Cache directory for PDB files
        self.cache_dir = "pdb_cache"
        self.cache_timeout = 7 * 24 * 3600  # 7 days cache
        
        # Ensure cache directory exists
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Protein target mappings for drug targets
        self.target_mappings = {
            'AMPK': {
                'search_terms': ['AMP-activated protein kinase', 'AMPK', '5\'-AMP-activated protein kinase'],
                'preferred_pdbs': ['4CFE', '5EXR', '4ZHX', '4REW'],
                'uniprot_ids': ['P54646', 'P54645'],
                'organism': 'Homo sapiens'
            },
            'PPARγ': {
                'search_terms': ['peroxisome proliferator-activated receptor gamma', 'PPARG', 'PPAR gamma'],
                'preferred_pdbs': ['2PRG', '3DZY', '1FM9', '2F4B'],
                'uniprot_ids': ['P37231'],
                'organism': 'Homo sapiens'
            },
            'PPARα': {
                'search_terms': ['peroxisome proliferator-activated receptor alpha', 'PPARA', 'PPAR alpha'],
                'preferred_pdbs': ['3VI8', '1K7L', '2P54'],
                'uniprot_ids': ['Q07869'],
                'organism': 'Homo sapiens'
            },
            'DPP-4': {
                'search_terms': ['dipeptidyl peptidase 4', 'DPP4', 'CD26'],
                'preferred_pdbs': ['1ORV', '1NU6', '1NU8', '2OLE'],
                'uniprot_ids': ['P27487'],
                'organism': 'Homo sapiens'
            },
            'DPP4': {
                'search_terms': ['dipeptidyl peptidase 4', 'DPP4', 'CD26'],
                'preferred_pdbs': ['1ORV', '1NU6', '1NU8', '2OLE'],
                'uniprot_ids': ['P27487'],
                'organism': 'Homo sapiens'
            },
            'Complex I': {
                'search_terms': ['NADH dehydrogenase', 'Complex I', 'respiratory complex I'],
                'preferred_pdbs': ['5LNK', '5LC5', '6G2J'],
                'uniprot_ids': ['P03886', 'P03915'],
                'organism': 'Homo sapiens'
            },
            'PPAR': {
                'search_terms': ['peroxisome proliferator-activated receptor gamma', 'PPARG', 'PPAR gamma'],
                'preferred_pdbs': ['2PRG', '3DZY', '1FM9', '2F4B'],
                'uniprot_ids': ['P37231'],
                'organism': 'Homo sapiens'
            }
        }
        
        logger.info("Real PDB Fetcher initialized with RCSB API access")
    
    def fetch_protein_structure(self, target_protein: str, prefer_with_ligand: bool = True) -> Optional[str]:
        """
        Fetch real protein structure from PDB for given target
        
        Args:
            target_protein: Target protein name (e.g., 'AMPK', 'PPARγ')
            prefer_with_ligand: Prefer structures with bound ligands
            
        Returns:
            PDB file content as string, or None if not found
        """
        try:
            logger.info(f"🔍 Fetching real PDB structure for {target_protein}")
            
            # Check cache first
            cached_structure = self._get_cached_structure(target_protein)
            if cached_structure:
                logger.info(f"📋 Using cached PDB structure for {target_protein}")
                return cached_structure
            
            # Get target mapping
            target_info = self.target_mappings.get(target_protein)
            if not target_info:
                logger.warning(f"⚠️ No mapping found for {target_protein}, using general search")
                target_info = {'search_terms': [target_protein], 'preferred_pdbs': []}
            
            # Try preferred PDBs first
            for pdb_id in target_info.get('preferred_pdbs', []):
                structure = self._fetch_pdb_by_id(pdb_id)
                if structure:
                    # Validate structure quality
                    if self._validate_structure_quality(structure, pdb_id):
                        self._cache_structure(target_protein, structure, pdb_id)
                        logger.info(f"✅ Retrieved preferred PDB {pdb_id} for {target_protein}")
                        return structure
            
            # Search for structures if preferred ones fail
            search_results = self._search_protein_structures(target_info['search_terms'], prefer_with_ligand)
            
            for pdb_id in search_results[:3]:  # Try top 3 results
                structure = self._fetch_pdb_by_id(pdb_id)
                if structure and self._validate_structure_quality(structure, pdb_id):
                    self._cache_structure(target_protein, structure, pdb_id)
                    logger.info(f"✅ Retrieved searched PDB {pdb_id} for {target_protein}")
                    return structure
            
            # Final fallback
            logger.warning(f"⚠️ No suitable PDB structure found for {target_protein}")
            return self._get_fallback_structure(target_protein)
            
        except Exception as e:
            logger.error(f"❌ PDB fetch failed for {target_protein}: {e}")
            return self._get_fallback_structure(target_protein)
    
    def _fetch_pdb_by_id(self, pdb_id: str) -> Optional[str]:
        """Fetch PDB file by ID from RCSB"""
        try:
            # Try compressed format first (faster)
            url = f"{self.rcsb_base_url}/{pdb_id.upper()}.pdb.gz"
            response = requests.get(url, timeout=30)
            
            if response.status_code == 200:
                # Decompress and return
                return gzip.decompress(response.content).decode('utf-8')
            
            # Try uncompressed format
            url = f"{self.rcsb_base_url}/{pdb_id.upper()}.pdb"
            response = requests.get(url, timeout=30)
            
            if response.status_code == 200:
                return response.text
            
            logger.warning(f"⚠️ PDB {pdb_id} not found (status: {response.status_code})")
            return None
            
        except Exception as e:
            logger.error(f"❌ Error fetching PDB {pdb_id}: {e}")
            return None
    
    def _search_protein_structures(self, search_terms: List[str], prefer_with_ligand: bool = True) -> List[str]:
        """Search for protein structures using RCSB API"""
        try:
            all_results = []
            
            for term in search_terms:
                # Construct search query
                query = {
                    "query": {
                        "type": "group",
                        "logical_operator": "and",
                        "nodes": [
                            {
                                "type": "terminal",
                                "service": "text",
                                "parameters": {
                                    "attribute": "struct.title",
                                    "operator": "contains_phrase",
                                    "value": term
                                }
                            },
                            {
                                "type": "terminal",
                                "service": "text",
                                "parameters": {
                                    "attribute": "rcsb_entity_source_organism.taxonomy_lineage.name",
                                    "operator": "exact_match",
                                    "value": "Homo sapiens"
                                }
                            }
                        ]
                    },
                    "request_options": {
                        "paginate": {
                            "start": 0,
                            "rows": 10
                        },
                        "results_content_type": ["experimental"],
                        "sort": [
                            {
                                "sort_by": "score",
                                "direction": "desc"
                            }
                        ]
                    },
                    "return_type": "entry"
                }
                
                # Add ligand preference
                if prefer_with_ligand:
                    query["query"]["nodes"].append({
                        "type": "terminal",
                        "service": "text",
                        "parameters": {
                            "attribute": "chem_comp.type",
                            "operator": "exact_match",
                            "value": "NON-POLYMER"
                        }
                    })
                
                response = requests.post(self.rcsb_search_url, json=query, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    if 'result_set' in data:
                        pdb_ids = [result['identifier'] for result in data['result_set']]
                        all_results.extend(pdb_ids)
                        
                        if pdb_ids:
                            logger.info(f"🔍 Found {len(pdb_ids)} structures for '{term}'")
                            break  # Use first successful search
                
                time.sleep(0.5)  # Rate limiting
            
            # Remove duplicates and return
            return list(dict.fromkeys(all_results))
            
        except Exception as e:
            logger.error(f"❌ PDB search failed: {e}")
            return []
    
    def _validate_structure_quality(self, pdb_content: str, pdb_id: str) -> bool:
        """Validate PDB structure quality"""
        try:
            # Basic validation checks
            lines = pdb_content.split('\n')
            
            # Check for ATOM records
            atom_count = sum(1 for line in lines if line.startswith('ATOM'))
            if atom_count < 50:  # Too few atoms
                logger.warning(f"⚠️ PDB {pdb_id} has too few atoms ({atom_count})")
                return False
            
            # Check for HETATM records (ligands)
            hetatm_count = sum(1 for line in lines if line.startswith('HETATM'))
            
            # Check for proper structure
            has_header = any(line.startswith('HEADER') for line in lines[:10])
            has_end = any(line.startswith('END') for line in lines[-10:])
            
            if not (has_header and has_end):
                logger.warning(f"⚠️ PDB {pdb_id} missing proper header/end")
                return False
            
            logger.info(f"✅ PDB {pdb_id} validation passed ({atom_count} atoms, {hetatm_count} heteroatoms)")
            return True
            
        except Exception as e:
            logger.error(f"❌ PDB validation failed for {pdb_id}: {e}")
            return False
    
    def _get_cached_structure(self, target_protein: str) -> Optional[str]:
        """Get cached PDB structure if available and not expired"""
        try:
            cache_file = os.path.join(self.cache_dir, f"{target_protein}.pdb")
            
            if os.path.exists(cache_file):
                # Check if cache is still valid
                file_age = time.time() - os.path.getmtime(cache_file)
                if file_age < self.cache_timeout:
                    with open(cache_file, 'r') as f:
                        return f.read()
                else:
                    # Cache expired, remove file
                    os.remove(cache_file)
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Cache read error for {target_protein}: {e}")
            return None
    
    def _cache_structure(self, target_protein: str, structure: str, pdb_id: str):
        """Cache PDB structure to disk"""
        try:
            cache_file = os.path.join(self.cache_dir, f"{target_protein}.pdb")
            
            # Add metadata to cached structure
            metadata = f"REMARK 999 CACHED FROM PDB ID: {pdb_id}\n"
            metadata += f"REMARK 999 CACHED ON: {datetime.now().isoformat()}\n"
            
            with open(cache_file, 'w') as f:
                f.write(metadata + structure)
            
            logger.info(f"💾 Cached PDB structure for {target_protein} (ID: {pdb_id})")
            
        except Exception as e:
            logger.error(f"❌ Cache write error for {target_protein}: {e}")
    
    def _get_fallback_structure(self, target_protein: str) -> str:
        """Generate minimal fallback structure when real PDB unavailable"""
        
        logger.warning(f"⚠️ Using fallback structure for {target_protein}")
        
        # Minimal protein structure with binding site
        fallback_structure = f"""HEADER    {target_protein.upper()} FALLBACK STRUCTURE                 {datetime.now().strftime('%d-%b-%y')}   FALL            
TITLE     FALLBACK {target_protein.upper()} STRUCTURE FOR DRUG BINDING ANALYSIS                  
REMARK   1 REFERENCE 1                                                          
REMARK   1  AUTH   CIPHERQ DRUG REPURPOSING PLATFORM                           
REMARK   1  TITL   FALLBACK PROTEIN STRUCTURE                                   
REMARK   2 RESOLUTION.    NOT APPLICABLE.                                        
REMARK   3 REFINEMENT.                                                          
REMARK   3   PROGRAM     : GENERATED                                           
REMARK   3   R VALUE     : NULL                                                
REMARK   3   FREE R VALUE: NULL                                                
REMARK 999 THIS IS A FALLBACK STRUCTURE - REAL PDB UNAVAILABLE
ATOM      1  N   ALA A   1      20.000  20.000  20.000  1.00 50.00           N  
ATOM      2  CA  ALA A   1      21.000  20.000  20.000  1.00 50.00           C  
ATOM      3  C   ALA A   1      21.500  21.000  20.000  1.00 50.00           C  
ATOM      4  O   ALA A   1      22.500  21.000  20.000  1.00 50.00           O  
ATOM      5  CB  ALA A   1      21.500  19.000  21.000  1.00 50.00           C  
ATOM      6  N   GLY A   2      21.000  22.000  20.000  1.00 50.00           N  
ATOM      7  CA  GLY A   2      21.500  23.000  20.000  1.00 50.00           C  
ATOM      8  C   GLY A   2      20.500  24.000  20.000  1.00 50.00           C  
ATOM      9  O   GLY A   2      19.500  24.000  20.000  1.00 50.00           O  
ATOM     10  N   VAL A   3      20.500  25.000  21.000  1.00 50.00           N  
ATOM     11  CA  VAL A   3      19.500  26.000  21.000  1.00 50.00           C  
ATOM     12  C   VAL A   3      18.500  26.000  20.000  1.00 50.00           C  
ATOM     13  O   VAL A   3      17.500  26.000  20.000  1.00 50.00           O  
ATOM     14  CB  VAL A   3      19.000  26.000  22.000  1.00 50.00           C  
ATOM     15  CG1 VAL A   3      18.000  27.000  22.000  1.00 50.00           C  
ATOM     16  CG2 VAL A   3      20.000  26.000  23.000  1.00 50.00           C  
HETATM   17  O   HOH S   1      25.000  25.000  25.000  1.00 60.00           O  
HETATM   18  O   HOH S   2      15.000  15.000  15.000  1.00 60.00           O  
END"""
        
        return fallback_structure
    
    def get_structure_metadata(self, pdb_id: str) -> Dict:
        """Get metadata for a PDB structure"""
        try:
            url = f"{self.rcsb_rest_url}/entry/{pdb_id.upper()}"
            response = requests.get(url, timeout=15)
            
            if response.status_code == 200:
                data = response.json()
                
                metadata = {
                    'pdb_id': pdb_id.upper(),
                    'title': data.get('struct', {}).get('title', 'Unknown'),
                    'resolution': data.get('rcsb_entry_info', {}).get('resolution_combined', [None])[0],
                    'method': data.get('exptl', [{}])[0].get('method', 'Unknown'),
                    'organism': data.get('rcsb_entity_source_organism', [{}])[0].get('scientific_name', 'Unknown'),
                    'release_date': data.get('rcsb_accession_info', {}).get('initial_release_date', 'Unknown'),
                    'ligands': self._extract_ligand_info(data)
                }
                
                return metadata
            
            return {'pdb_id': pdb_id.upper(), 'error': 'Metadata not available'}
            
        except Exception as e:
            logger.error(f"❌ Metadata fetch failed for {pdb_id}: {e}")
            return {'pdb_id': pdb_id.upper(), 'error': str(e)}
    
    def _extract_ligand_info(self, pdb_data: Dict) -> List[Dict]:
        """Extract ligand information from PDB metadata"""
        ligands = []
        
        try:
            entities = pdb_data.get('rcsb_entry_container_identifiers', {}).get('non_polymer_entity_ids', [])
            
            for entity_id in entities:
                # This is simplified - real implementation would fetch detailed ligand info
                ligands.append({
                    'entity_id': entity_id,
                    'type': 'ligand'
                })
        
        except Exception as e:
            logger.warning(f"⚠️ Ligand extraction failed: {e}")
        
        return ligands
    
    def clear_cache(self):
        """Clear PDB structure cache"""
        try:
            import shutil
            if os.path.exists(self.cache_dir):
                shutil.rmtree(self.cache_dir)
                os.makedirs(self.cache_dir, exist_ok=True)
                logger.info("🗑️ PDB cache cleared")
        except Exception as e:
            logger.error(f"❌ Cache clear failed: {e}")

def create_pdb_fetcher_interface():
    """Create Streamlit interface for PDB fetcher testing"""
    
    st.markdown("## 🧬 Real PDB Structure Fetcher")
    
    fetcher = RealPDBFetcher()
    
    # Target selection
    target_options = list(fetcher.target_mappings.keys())
    selected_target = st.selectbox("Select protein target:", target_options)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Fetch Real Structure", type="primary"):
            with st.spinner(f"🔍 Fetching real PDB structure for {selected_target}..."):
                structure = fetcher.fetch_protein_structure(selected_target)
                
                if structure:
                    st.success(f"✅ Successfully fetched PDB structure for {selected_target}")
                    
                    # Show structure info
                    lines = structure.split('\n')
                    header_lines = [line for line in lines if line.startswith(('HEADER', 'TITLE', 'REMARK'))][:10]
                    
                    st.text_area("Structure Preview:", '\n'.join(header_lines), height=200)
                    
                    # Structure stats
                    atom_count = sum(1 for line in lines if line.startswith('ATOM'))
                    hetatm_count = sum(1 for line in lines if line.startswith('HETATM'))
                    
                    st.info(f"📊 Structure contains {atom_count} protein atoms and {hetatm_count} heteroatoms")
                    
                else:
                    st.error(f"❌ Failed to fetch structure for {selected_target}")
    
    with col2:
        if st.button("Clear Cache"):
            fetcher.clear_cache()
            st.success("🗑️ PDB cache cleared")
    
    # Show target mapping info
    if selected_target in fetcher.target_mappings:
        target_info = fetcher.target_mappings[selected_target]
        
        st.markdown("### 🎯 Target Information")
        st.write(f"**Search Terms:** {', '.join(target_info['search_terms'])}")
        st.write(f"**Preferred PDBs:** {', '.join(target_info['preferred_pdbs'])}")
        st.write(f"**UniProt IDs:** {', '.join(target_info['uniprot_ids'])}")

if __name__ == "__main__":
    # Test the PDB fetcher
    fetcher = RealPDBFetcher()
    
    # Test protein structure fetching
    test_proteins = ["AMPK", "PPARγ", "DPP-4"]
    
    for protein in test_proteins:
        print(f"\n=== Testing {protein} ===")
        structure = fetcher.fetch_protein_structure(protein)
        
        if structure:
            lines = structure.split('\n')
            atom_count = sum(1 for line in lines if line.startswith('ATOM'))
            print(f"✅ {protein}: {atom_count} atoms fetched")
        else:
            print(f"❌ {protein}: Failed to fetch structure")