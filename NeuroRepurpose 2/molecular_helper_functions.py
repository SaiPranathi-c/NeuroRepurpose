"""
Molecular Helper Functions for 3D Visualization
Provides sample molecular structures for testing and development
"""

def create_sample_molecule_structure(drug_name="Metformin"):
    """Create a sample molecule structure for testing"""
    # Sample SDF format for Metformin
    sdf_data = """Metformin
  Mrv2014 01011200002D          

  5  4  0  0  0  0            999 V2000
   -1.2375    0.7145    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5230    0.3020    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
    0.1915    0.7145    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.9060    0.3020    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5230   -0.5230    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  3  4  1  0  0  0  0
  2  5  1  0  0  0  0
M  END
$$$$"""
    return sdf_data

def generate_sample_protein_structure(target_protein="DPP-4"):
    """Generate a sample protein structure for testing"""
    # Sample PDB format for basic protein structure
    pdb_data = """ATOM      1  N   ALA A   1      20.154  16.967  26.362  1.00 10.00           N  
ATOM      2  CA  ALA A   1      21.618  16.967  26.362  1.00 10.00           C  
ATOM      3  C   ALA A   1      22.085  18.411  26.362  1.00 10.00           C  
ATOM      4  O   ALA A   1      21.314  19.369  26.362  1.00 10.00           O  
ATOM      5  CB  ALA A   1      22.085  16.251  25.097  1.00 10.00           C  
ATOM      6  N   GLY A   2      23.390  18.539  26.362  1.00 10.00           N  
ATOM      7  CA  GLY A   2      23.857  19.913  26.362  1.00 10.00           C  
ATOM      8  C   GLY A   2      25.378  19.913  26.362  1.00 10.00           C  
ATOM      9  O   GLY A   2      26.056  18.885  26.362  1.00 10.00           O  
END"""
    return pdb_data

def generate_sample_drug_pose(drug_name="Metformin", confidence=0.85):
    """Generate a sample drug pose with given confidence"""
    sdf_data = create_sample_molecule_structure(drug_name)
    return {
        'sdf_data': sdf_data,
        'confidence': confidence,
        'pose_id': 1
    }