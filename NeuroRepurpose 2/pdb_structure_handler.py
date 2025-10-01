#!/usr/bin/env python3
"""
PDB Structure Handler for Molecular Docking
Downloads and processes protein structures for drug repurposing analysis
"""

import requests
import io
import logging
from typing import Dict, List, Any, Optional, Tuple
import re
from datetime import datetime

logger = logging.getLogger(__name__)

class PDBStructureHandler:
    """
    Handle PDB structure downloading and processing for molecular docking
    Supports real protein structures from RCSB PDB database
    """
    
    def __init__(self):
        self.pdb_base_url = "https://files.rcsb.org/download"
        self.pdb_info_url = "https://data.rcsb.org/rest/v1/core/entry"
        
        # Drug repurposing target PDB structures (Alzheimer's + Diabetes + Others)
        self.alzheimer_targets = {
            'BACE1': {
                'pdb_ids': ['2IQG', '2VIJ', '2VIK', '4DPF', '5ENM'],
                'description': 'Beta-secretase 1 (BACE1)',
                'preferred': '2IQG'  # Good resolution with inhibitor
            },
            'ACE': {
                'pdb_ids': ['1UZF', '1UZE', '2X8Z', '2X90', '9QAV'],
                'description': 'Angiotensin-Converting Enzyme',
                'preferred': '1UZF'  # Captopril complex
            },
            'AChE': {
                'pdb_ids': ['1ACJ', '1B41', '4EY7', '6O4W'],
                'description': 'Acetylcholinesterase',
                'preferred': '1ACJ'  # Classic structure
            },
            'Tau': {
                'pdb_ids': ['5O3L', '5O3O', '6HRE', '6CVN'],
                'description': 'Tau Protein Fibril',
                'preferred': '5O3L'  # Paired helical filaments
            },
            'GammaSec': {
                'pdb_ids': ['6IDF', '5A63', '5FN2'],
                'description': 'Gamma-secretase Complex',
                'preferred': '6IDF'  # Cryo-EM structure
            },
            # **DIABETES DRUG TARGETS**: Add missing diabetes target structures
            'AMPK': {
                'pdb_ids': ['4CFE', '4REW', '4ZHX', '5KQ5', '6B1I'],
                'description': 'AMP-activated protein kinase (AMPK)',
                'preferred': '4CFE'  # AMPK alpha1/beta1/gamma1 complex with AMP
            },
            'DPP4': {
                'pdb_ids': ['1ORV', '2OLE', '3HAC', '3W2T', '4A5S'],
                'description': 'Dipeptidyl peptidase-4 (DPP-4)',
                'preferred': '1ORV'  # DPP4 with sitagliptin
            },
            'INSULIN_RECEPTOR': {
                'pdb_ids': ['1IRK', '4ZXB', '3LOH', '6SOF', '6CE7'],
                'description': 'Insulin receptor tyrosine kinase domain',
                'preferred': '1IRK'  # Insulin receptor kinase domain
            },
            'PPAR': {
                'pdb_ids': ['3DZY', '3DZU', '2PRG', '1FM6', '1KKQ'],
                'description': 'Peroxisome proliferator-activated receptor gamma (PPARγ)',
                'preferred': '3DZY'  # PPARγ with rosiglitazone
            },
            # **ATORVASTATIN TARGET**: HMG-CoA Reductase
            'HMGCR': {
                'pdb_ids': ['1HWK', '1HWL', '1DQ8', '1DQ9', '3CCW'],
                'description': 'HMG-CoA Reductase (HMGCR)',
                'preferred': '1HWK'  # Atorvastatin complex
            },
            'HMG-CoA reductase': {
                'pdb_ids': ['1HWK', '1HWL', '1DQ8', '1DQ9', '3CCW'],
                'description': 'HMG-CoA Reductase (HMGCR)',
                'preferred': '1HWK'  # Atorvastatin complex
            },
            # **METOPROLOL TARGET**: Beta-1 Adrenergic Receptor
            'ADRB1': {
                'pdb_ids': ['2VT4', '4AMJ', '4AMI', '4BVN', '6IBL'],
                'description': 'Beta-1 adrenergic receptor (ADRB1)',
                'preferred': '2VT4'  # Beta-blocker bound structure
            },
            'Beta-1 receptor': {
                'pdb_ids': ['2VT4', '4AMJ', '4AMI', '4BVN', '6IBL'],
                'description': 'Beta-1 adrenergic receptor (ADRB1)',
                'preferred': '2VT4'  # Beta-blocker bound structure
            }
        }
    
    def download_pdb_structure(self, pdb_id: str) -> Optional[str]:
        """Download PDB structure from RCSB database"""
        try:
            url = f"{self.pdb_base_url}/{pdb_id.upper()}.pdb"
            response = requests.get(url, timeout=30)
            
            if response.status_code == 200:
                pdb_content = response.text
                if self.validate_pdb_structure(pdb_content):
                    logger.info(f"Successfully downloaded PDB {pdb_id}")
                    return pdb_content
                else:
                    logger.error(f"Invalid PDB structure for {pdb_id}")
                    return None
            else:
                logger.error(f"Failed to download PDB {pdb_id}: {response.status_code}")
                return None
                
        except Exception as e:
            logger.error(f"Error downloading PDB {pdb_id}: {str(e)}")
            return None
    
    def validate_pdb_structure(self, pdb_content: str) -> bool:
        """Validate PDB structure format and content"""
        try:
            if not pdb_content or len(pdb_content.strip()) < 100:
                return False
            
            lines = pdb_content.strip().split('\n')
            
            # Check for essential PDB components
            has_header = any(line.startswith('HEADER') for line in lines[:10])
            has_atoms = any(line.startswith('ATOM') for line in lines)
            has_end = any(line.startswith('END') for line in lines[-5:])
            
            return has_atoms and (has_header or has_end)
            
        except Exception as e:
            logger.error(f"PDB validation error: {str(e)}")
            return False
    
    def clean_pdb_structure(self, pdb_content: str, 
                           preserve_metals: bool = True,
                           preserve_waters: bool = False) -> str:
        """Clean and prepare PDB structure for docking"""
        try:
            lines = pdb_content.split('\n')
            cleaned_lines = []
            
            for line in lines:
                line_type = line[:6].strip()
                
                # Keep essential structural information
                if line_type in ['HEADER', 'TITLE', 'COMPND', 'SOURCE', 'REMARK']:
                    cleaned_lines.append(line)
                
                # Keep protein atoms
                elif line_type == 'ATOM':
                    # Extract atom info
                    if len(line) >= 54:
                        atom_name = line[12:16].strip()
                        residue = line[17:20].strip()
                        
                        # Keep standard amino acids
                        standard_aa = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLU', 'GLN', 
                                     'GLY', 'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 
                                     'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']
                        
                        if residue in standard_aa:
                            cleaned_lines.append(line)
                
                # Handle metal ions (important for ACE - Zn2+)
                elif line_type == 'HETATM' and preserve_metals:
                    if len(line) >= 54:
                        atom_name = line[12:16].strip()
                        residue = line[17:20].strip()
                        
                        # Preserve important metal ions
                        metals = ['ZN', 'MG', 'CA', 'FE', 'MN', 'CU', 'CO']
                        if residue in metals or atom_name in metals:
                            cleaned_lines.append(line)
                        
                        # Preserve structural waters if requested
                        elif preserve_waters and residue == 'HOH':
                            cleaned_lines.append(line)
                
                # Keep connectivity and end markers
                elif line_type in ['CONECT', 'END', 'ENDMDL']:
                    cleaned_lines.append(line)
            
            # Add END if not present
            if not any(line.startswith('END') for line in cleaned_lines[-3:]):
                cleaned_lines.append('END')
            
            cleaned_pdb = '\n'.join(cleaned_lines)
            logger.info("PDB structure cleaned and prepared for docking")
            
            return cleaned_pdb
            
        except Exception as e:
            logger.error(f"PDB cleaning error: {str(e)}")
            return pdb_content  # Return original if cleaning fails
    
    def get_target_structure(self, target_name: str, 
                           structure_preference: str = 'preferred') -> Optional[str]:
        """Get appropriate PDB structure for target protein"""
        
        target_name_upper = target_name.upper()
        
        # Find matching target
        target_info = None
        for key, info in self.alzheimer_targets.items():
            if key.upper() in target_name_upper or target_name_upper in key.upper():
                target_info = info
                break
        
        if not target_info:
            logger.warning(f"No predefined structures for {target_name}")
            return None
        
        # Select PDB ID
        if structure_preference == 'preferred':
            pdb_id = target_info['preferred']
        else:
            pdb_id = target_info['pdb_ids'][0]  # Use first available
        
        logger.info(f"Selected PDB {pdb_id} for {target_name}")
        
        # Download and process structure
        pdb_content = self.download_pdb_structure(pdb_id)
        
        if pdb_content:
            # Clean structure based on target type
            preserve_metals = 'ACE' in target_name_upper  # ACE needs Zn2+
            cleaned_pdb = self.clean_pdb_structure(
                pdb_content, 
                preserve_metals=preserve_metals,
                preserve_waters=False
            )
            
            # **CACHE THE STRUCTURE** - Save with target name for 3D viewer
            try:
                import os
                cache_dir = './pdb_cache'
                if not os.path.exists(cache_dir):
                    os.makedirs(cache_dir)
                
                # Save with target name and PDB ID for easy finding
                cache_filename = f"{cache_dir}/{target_name}_{pdb_id}.pdb"
                with open(cache_filename, 'w') as f:
                    f.write(cleaned_pdb)
                
                logger.info(f"PDB structure cached: {cache_filename}")
                
            except Exception as e:
                logger.warning(f"Could not cache PDB structure: {e}")
            
            return cleaned_pdb
        
        return None
    
    def get_drug_smiles(self, drug_name: str) -> Optional[str]:
        """Get SMILES string for drugs - DYNAMIC PubChem fetching (no hardcoding)"""
        
        # **DYNAMIC APPROACH**: First try PubChem API, then fallback cache
        try:
            # Try dynamic PubChem fetch first
            smiles = self.fetch_smiles_from_pubchem(drug_name)
            if smiles:
                logger.info(f"Retrieved SMILES for {drug_name} from PubChem: {smiles}")
                return smiles
        except Exception as e:
            logger.warning(f"PubChem fetch failed for {drug_name}: {e}")
        
        # Fallback to cache only if PubChem fails
        drug_smiles_db = {
            'CAPTOPRIL': 'CC(CS)C(=O)N1CCCC1C(=O)O',
            'LISINOPRIL': 'CCCCN[C@@H](CCc1ccccc1)C(=O)N[C@@H](CCCNC(=N)N)C(=O)O',  # Added missing drug
            'ENALAPRIL': 'CCOC(=O)[C@H](CCc1ccccc1)NC(C)C(=O)N1CCC[C@H]1C(=O)O',
            'ENALAPRIL': 'CCOC(=O)C(CCc1ccccc1)NC(C)C(=O)N2CCCC2C(=O)O',
            'ENALAPRILAT': 'CC(C(=O)N1CCCC1C(=O)O)NC(CCc2ccccc2)C(=O)O',  # Active form
            'CURCUMIN': 'COc1cc(C=CC(=O)CC(=O)C=Cc2ccc(O)c(OC)c2)ccc1O',
            'METFORMIN': 'CN(C)C(=N)NC(=N)N',
            'SIMVASTATIN': 'CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C2C1',
            'DONEPEZIL': 'COc1cc2c(cc1OC)C(=O)C(CC3CCN(Cc4ccccc4)CC3)C2',
            'RIVASTIGMINE': 'CCN(C)C(=O)Oc1cccc(C(C)N(C)C)c1',
            'MEMANTINE': 'CC12CC3CC(C1)CC(C3)(C2)N',
            'GALANTAMINE': 'COc1ccc2c3c1OC4C5C3CCN5CC(O)C4C=C2',
            'IBUPROFEN': 'CC(C)Cc1ccc(C(C)C(=O)O)cc1',
            'ASPIRIN': 'CC(=O)Oc1ccccc1C(=O)O',
            'WARFARIN': 'CC(=O)CC(c1ccccc1)c2c(O)c3ccccc3oc2=O',
            'LITHIUM': '[Li+]',  # Simple ion
            'VALPROIC_ACID': 'CCCC(CCC)C(=O)O'
        }
        
        drug_name_upper = drug_name.upper().replace(' ', '_')
        
        # Try direct match
        if drug_name_upper in drug_smiles_db:
            return drug_smiles_db[drug_name_upper]
        
        # Try partial matches
        for key, smiles in drug_smiles_db.items():
            if drug_name_upper in key or key in drug_name_upper:
                return smiles
        
        logger.warning(f"No SMILES found for {drug_name} in cache or PubChem")
        return None
    
    def fetch_smiles_from_pubchem(self, drug_name: str) -> Optional[str]:
        """Fetch SMILES from PubChem API dynamically"""
        try:
            # Clean drug name for API call
            clean_name = drug_name.strip().replace(' ', '%20')
            
            # PubChem REST API - compound search by name
            search_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{clean_name}/property/CanonicalSMILES/json"
            
            response = requests.get(search_url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                logger.info(f"PubChem response for {drug_name}: {data}")
                
                # **FIX**: Handle different PubChem response formats
                if 'PropertyTable' in data and 'Properties' in data['PropertyTable']:
                    properties = data['PropertyTable']['Properties'][0]
                    # **FIXED**: Handle PubChem's actual response format
                    smiles = (properties.get('CanonicalSMILES') or 
                             properties.get('ConnectivitySMILES') or  # PubChem actually returns this!
                             properties.get('canonical_smiles') or
                             properties.get('SMILES') or
                             properties.get('smiles'))
                    if smiles:
                        logger.info(f"PubChem SMILES for {drug_name}: {smiles}")
                        return smiles
                elif 'PC_Compounds' in data:
                    # Alternative PubChem format
                    try:
                        smiles = data['PC_Compounds'][0]['props'][0]['value']['sval']
                        logger.info(f"PubChem SMILES (alt format) for {drug_name}: {smiles}")
                        return smiles
                    except (KeyError, IndexError):
                        pass
                
                logger.warning(f"PubChem API returned no SMILES in expected format for {drug_name}")
            else:
                logger.warning(f"PubChem API returned status {response.status_code} for {drug_name}")
            
            return None
            
        except Exception as e:
            logger.error(f"Error fetching SMILES from PubChem for {drug_name}: {e}")
            return None
    
    def prepare_docking_pair(self, drug_name: str, target_name: str) -> Optional[Tuple[str, str]]:
        """Prepare drug-target pair for molecular docking"""
        
        try:
            # Get target structure
            pdb_structure = self.get_target_structure(target_name)
            if not pdb_structure:
                logger.error(f"Could not obtain structure for {target_name}")
                return None
            
            # Get drug SMILES
            drug_smiles = self.get_drug_smiles(drug_name)
            if not drug_smiles:
                logger.error(f"Could not obtain SMILES for {drug_name}")
                return None
            
            logger.info(f"Successfully prepared {drug_name} to {target_name} for docking")
            return (drug_smiles, pdb_structure)
            
        except Exception as e:
            logger.error(f"Error preparing docking pair: {str(e)}")
            return None
    
    def get_available_targets(self) -> Dict[str, Any]:
        """Get list of available target structures"""
        return {
            name: {
                'description': info['description'],
                'pdb_ids': info['pdb_ids'],
                'preferred_structure': info['preferred']
            }
            for name, info in self.alzheimer_targets.items()
        }
    
    def get_protein_structure(self, target_name: str) -> Optional[str]:
        """Get protein structure for target - wrapper for get_target_structure"""
        return self.get_target_structure(target_name)
    
    def get_structure_info(self, pdb_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata about PDB structure"""
        try:
            url = f"{self.pdb_info_url}/{pdb_id.upper()}"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                info = response.json()
                return {
                    'pdb_id': pdb_id.upper(),
                    'title': info.get('struct', {}).get('title', 'Unknown'),
                    'resolution': info.get('rcsb_entry_info', {}).get('resolution_combined', 'Unknown'),
                    'release_date': info.get('rcsb_accession_info', {}).get('initial_release_date', 'Unknown'),
                    'experimental_method': info.get('exptl', [{}])[0].get('method', 'Unknown')
                }
            else:
                return None
                
        except Exception as e:
            logger.error(f"Error getting PDB info: {str(e)}")
            return None


def get_pdb_handler() -> PDBStructureHandler:
    """Get configured PDB handler instance"""
    return PDBStructureHandler()


# Example usage
if __name__ == "__main__":
    handler = PDBStructureHandler()
    
    # Test ACE structure download
    ace_structure = handler.get_target_structure("ACE")
    if ace_structure:
        print("ACE structure downloaded successfully!")
        print(f"Length: {len(ace_structure)} characters")
    
    # Test drug SMILES
    captopril_smiles = handler.get_drug_smiles("CAPTOPRIL")
    if captopril_smiles:
        print(f"Captopril SMILES: {captopril_smiles}")
    
    # Test docking pair preparation
    docking_pair = handler.prepare_docking_pair("CAPTOPRIL", "ACE")
    if docking_pair:
        print("Docking pair prepared successfully!")