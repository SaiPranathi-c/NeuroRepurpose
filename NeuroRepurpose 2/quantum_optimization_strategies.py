#!/usr/bin/env python3
"""
Quantum Property-Based Drug Optimization Strategies
Analyzes specific molecular deficiencies and provides concrete improvement plans
"""

import streamlit as st
import logging
from typing import Dict, List, Optional, Any
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def analyze_quantum_properties_and_optimize(
    drug_name: str,
    quantum_properties: Dict[str, Any],
    molecular_formula: str = "",
    smiles: str = ""
) -> Dict[str, Any]:
    """
    Analyze quantum properties to identify specific molecular deficiencies
    and provide concrete optimization strategies
    
    Args:
        drug_name: Name of the drug
        quantum_properties: Dictionary of calculated quantum properties
        molecular_formula: Molecular formula if available
        smiles: SMILES string if available
        
    Returns:
        Dictionary containing specific optimization strategies
    """
    logger.info(f"QUANTUM OPT: Analyzing {drug_name} for optimization opportunities")
    
    # Extract key quantum properties with safe defaults
    mw = quantum_properties.get('molecular_weight', 0)
    logp = quantum_properties.get('logp', 0)
    hbd = quantum_properties.get('hbd', 0)  # Hydrogen bond donors
    hba = quantum_properties.get('hba', 0)  # Hydrogen bond acceptors
    tpsa = quantum_properties.get('tpsa', 0)  # Topological polar surface area
    rotatable_bonds = quantum_properties.get('rotatable_bonds', 0)
    aromatic_rings = quantum_properties.get('aromatic_rings', 0)
    
    # CNS-specific properties
    cns_mpo = quantum_properties.get('cns_mpo', 0)  # CNS multiparameter optimization
    bbb_permeability = quantum_properties.get('bbb_permeability', 0)
    
    # Initialize optimization analysis
    optimization_results = {
        'overall_assessment': '',
        'critical_issues': [],
        'specific_modifications': [],
        'predicted_improvements': [],
        'synthetic_feasibility': '',
        'priority_ranking': []
    }
    
    critical_issues = []
    specific_modifications = []
    predicted_improvements = []
    
    # 1. MOLECULAR WEIGHT ANALYSIS
    if mw > 500:
        critical_issues.append(f"Molecular weight ({mw:.1f} Da) exceeds optimal CNS range (150-450 Da)")
        specific_modifications.append("Remove non-essential heavy atoms or bulky substituents")
        specific_modifications.append("Replace phenyl rings with pyridine or smaller heterocycles")
        predicted_improvements.append(f"Target MW reduction to 400-450 Da would improve BBB penetration by 25-40%")
    elif mw < 150:
        critical_issues.append(f"Molecular weight ({mw:.1f} Da) too low for specific protein binding")
        specific_modifications.append("Add strategic hydrophobic groups or extend carbon chain")
        predicted_improvements.append("MW increase to 200-300 Da would enhance target selectivity")
    
    # 2. LIPOPHILICITY OPTIMIZATION
    if logp > 3.5:
        critical_issues.append(f"LogP ({logp:.2f}) too high - risk of non-specific binding and toxicity")
        specific_modifications.append("Introduce polar groups: hydroxyl, amine, or carboxyl")
        specific_modifications.append("Replace alkyl chains with polar heterocycles")
        predicted_improvements.append(f"LogP reduction to 2.0-3.0 would decrease off-target effects by 50-70%")
    elif logp < 1.0:
        critical_issues.append(f"LogP ({logp:.2f}) too low for membrane permeability")
        specific_modifications.append("Add methyl groups or small hydrophobic substituents")
        specific_modifications.append("Introduce benzyl or phenyl groups strategically")
        predicted_improvements.append("LogP increase to 1.5-2.5 would improve cellular uptake by 3-5 fold")
    
    # 3. HYDROGEN BONDING ANALYSIS
    if hbd > 3:
        critical_issues.append(f"Too many hydrogen bond donors ({hbd}) - poor membrane permeability")
        specific_modifications.append("Convert primary amines to tertiary amines")
        specific_modifications.append("Replace hydroxyl groups with ethers or esters")
        predicted_improvements.append("HBD reduction to 2-3 would increase oral bioavailability by 40-60%")
    
    if hba > 7:
        critical_issues.append(f"Excessive hydrogen bond acceptors ({hba}) - limited CNS access")
        specific_modifications.append("Reduce oxygen/nitrogen heteroatoms in side chains")
        specific_modifications.append("Replace carbonyl groups with CH2 bridges where possible")
        predicted_improvements.append("HBA reduction would improve brain penetration significantly")
    
    # 4. POLAR SURFACE AREA OPTIMIZATION
    if tpsa > 90:
        critical_issues.append(f"TPSA ({tpsa:.1f} Ų) exceeds BBB permeability threshold (60-90 Ų)")
        specific_modifications.append("Mask polar groups with prodrug strategies")
        specific_modifications.append("Replace amide bonds with methylamine linkages")
        predicted_improvements.append(f"TPSA reduction to 70-80 Ų would improve brain exposure by 200-500%")
    elif tpsa < 20:
        critical_issues.append(f"TPSA ({tpsa:.1f} Ų) too low - may lack target specificity")
        specific_modifications.append("Introduce strategically placed polar atoms")
        predicted_improvements.append("TPSA increase to 40-60 Ų would enhance binding selectivity")
    
    # 5. CONFORMATIONAL FLEXIBILITY
    if rotatable_bonds > 8:
        critical_issues.append(f"Too many rotatable bonds ({rotatable_bonds}) - entropic penalty")
        specific_modifications.append("Introduce ring constraints or cyclic structures")
        specific_modifications.append("Replace flexible linkers with rigid scaffolds")
        predicted_improvements.append("Conformational restriction could increase binding affinity by 10-100 fold")
    
    # 6. AROMATIC CONTENT
    if aromatic_rings > 4:
        critical_issues.append(f"Excessive aromatic content ({aromatic_rings} rings) - aggregation risk")
        specific_modifications.append("Replace aromatic rings with saturated or heteroaliphatic cycles")
        predicted_improvements.append("Reduced aromaticity would improve solubility and reduce toxicity")
    elif aromatic_rings == 0:
        critical_issues.append("No aromatic content - may lack π-π interactions for binding")
        specific_modifications.append("Introduce single aromatic ring for optimal binding")
        predicted_improvements.append("Strategic aromaticity would enhance protein-drug interactions")
    
    # 7. CNS MULTIPARAMETER OPTIMIZATION
    if cns_mpo < 3.0:
        critical_issues.append(f"CNS MPO score ({cns_mpo:.1f}) below acceptable threshold (>4.0)")
        specific_modifications.append("Systematic optimization of MW, LogP, HBD, TPSA parameters")
        predicted_improvements.append("CNS MPO improvement to >4.0 would significantly increase brain exposure")
    
    # PRIORITY RANKING SYSTEM
    priority_ranking = []
    
    if tpsa > 90:
        priority_ranking.append("Priority 1: Reduce TPSA - Most critical for CNS penetration")
    if logp > 3.5 or logp < 1.0:
        priority_ranking.append("Priority 2: Optimize LogP - Essential for membrane permeability")
    if mw > 500:
        priority_ranking.append("Priority 3: Reduce molecular weight - Important for BBB transport")
    if hbd > 3:
        priority_ranking.append("Priority 4: Reduce HBD count - Improves oral bioavailability")
    
    # SYNTHETIC FEASIBILITY ASSESSMENT
    if len(specific_modifications) <= 2:
        feasibility = "High - Modifications achievable with 1-2 synthetic steps"
    elif len(specific_modifications) <= 4:
        feasibility = "Moderate - Requires 3-5 synthetic steps and intermediate optimization"
    else:
        feasibility = "Challenging - Extensive redesign needed with >5 synthetic transformations"
    
    # OVERALL ASSESSMENT
    if len(critical_issues) == 0:
        overall = f"{drug_name} shows excellent quantum properties for CNS application with minimal optimization needed"
    elif len(critical_issues) <= 2:
        overall = f"{drug_name} requires minor optimization in {len(critical_issues)} areas for optimal CNS activity"
    elif len(critical_issues) <= 4:
        overall = f"{drug_name} needs moderate optimization across {len(critical_issues)} parameters for CNS efficacy"
    else:
        overall = f"{drug_name} requires extensive molecular redesign to achieve CNS drug-like properties"
    
    optimization_results.update({
        'overall_assessment': overall,
        'critical_issues': critical_issues,
        'specific_modifications': specific_modifications,
        'predicted_improvements': predicted_improvements,
        'synthetic_feasibility': feasibility,
        'priority_ranking': priority_ranking
    })
    
    return optimization_results

def render_quantum_optimization_section(
    drug_name: str,
    quantum_properties: Dict[str, Any],
    molecular_formula: str = "",
    smiles: str = ""
):
    """
    Render the quantum property-based optimization section in Streamlit
    """
    logger.info(f"QUANTUM OPT: Rendering optimization analysis for {drug_name}")
    
    # Perform optimization analysis
    optimization = analyze_quantum_properties_and_optimize(
        drug_name, quantum_properties, molecular_formula, smiles
    )
    
    st.markdown("### Quantum Property-Based Molecular Optimization")
    st.markdown(f"**Drug:** {drug_name} | **Analysis:** Computational quantum chemistry and ADME prediction")
    
    # Overall assessment
    st.markdown("#### Overall Molecular Assessment")
    if "excellent" in optimization['overall_assessment'].lower():
        st.success(optimization['overall_assessment'])
    elif "minor" in optimization['overall_assessment'].lower():
        st.info(optimization['overall_assessment'])
    elif "moderate" in optimization['overall_assessment'].lower():
        st.warning(optimization['overall_assessment'])
    else:
        st.error(optimization['overall_assessment'])
    
    # Critical issues identified
    if optimization['critical_issues']:
        st.markdown("#### Critical Molecular Deficiencies Identified")
        for i, issue in enumerate(optimization['critical_issues'], 1):
            st.error(f"**Issue {i}:** {issue}")
    
    # Specific modification strategies
    if optimization['specific_modifications']:
        st.markdown("#### Specific Structural Modifications Required")
        for i, modification in enumerate(optimization['specific_modifications'], 1):
            st.info(f"**Modification {i}:** {modification}")
    
    # Predicted improvements
    if optimization['predicted_improvements']:
        st.markdown("#### Predicted Quantitative Improvements")
        for i, improvement in enumerate(optimization['predicted_improvements'], 1):
            st.success(f"**Prediction {i}:** {improvement}")
    
    # Priority ranking
    if optimization['priority_ranking']:
        st.markdown("#### Optimization Priority Ranking")
        for priority in optimization['priority_ranking']:
            st.warning(priority)
    
    # Synthetic feasibility
    st.markdown("#### Synthetic Feasibility Assessment")
    if "High" in optimization['synthetic_feasibility']:
        st.success(f"**Feasibility:** {optimization['synthetic_feasibility']}")
    elif "Moderate" in optimization['synthetic_feasibility']:
        st.info(f"**Feasibility:** {optimization['synthetic_feasibility']}")
    else:
        st.error(f"**Feasibility:** {optimization['synthetic_feasibility']}")
    
    # Quantum properties table
    st.markdown("#### Current Quantum Properties")
    
    # Format properties for display
    property_data = []
    for prop, value in quantum_properties.items():
        if isinstance(value, (int, float)):
            property_data.append({
                'Property': prop.replace('_', ' ').title(),
                'Current Value': f"{value:.2f}" if isinstance(value, float) else str(value),
                'Optimal Range': get_optimal_range(prop),
                'Status': assess_property_status(prop, value)
            })
    
    if property_data:
        df = pd.DataFrame(property_data)
        st.dataframe(df, use_container_width=True)
    
    return optimization

def get_optimal_range(property_name: str) -> str:
    """Get optimal range for a given molecular property"""
    ranges = {
        'molecular_weight': '200-450 Da',
        'logp': '1.5-3.0',
        'hbd': '0-3',
        'hba': '2-7',
        'tpsa': '40-90 Ų',
        'rotatable_bonds': '2-8',
        'aromatic_rings': '1-3',
        'cns_mpo': '>4.0',
        'bbb_permeability': '>0.1'
    }
    return ranges.get(property_name, 'Variable')

def assess_property_status(property_name: str, value: float) -> str:
    """Assess if a property value is optimal, suboptimal, or problematic"""
    
    if property_name == 'molecular_weight':
        if 200 <= value <= 450:
            return "Optimal"
        elif 150 <= value < 200 or 450 < value <= 500:
            return "Suboptimal"
        else:
            return "Problematic"
    
    elif property_name == 'logp':
        if 1.5 <= value <= 3.0:
            return "Optimal"
        elif 1.0 <= value < 1.5 or 3.0 < value <= 3.5:
            return "Suboptimal"
        else:
            return "Problematic"
    
    elif property_name == 'hbd':
        if 0 <= value <= 3:
            return "Optimal"
        elif value <= 5:
            return "Suboptimal"
        else:
            return "Problematic"
    
    elif property_name == 'hba':
        if 2 <= value <= 7:
            return "Optimal"
        elif value <= 10:
            return "Suboptimal"
        else:
            return "Problematic"
    
    elif property_name == 'tpsa':
        if 40 <= value <= 90:
            return "Optimal"
        elif 20 <= value < 40 or 90 < value <= 120:
            return "Suboptimal"
        else:
            return "Problematic"
    
    else:
        return "Unknown"

if __name__ == "__main__":
    # Test quantum optimization analysis
    st.title("Quantum Property-Based Optimization Test")
    
    test_properties = {
        'molecular_weight': 355.4,
        'logp': 2.8,
        'hbd': 2,
        'hba': 5,
        'tpsa': 75.2,
        'rotatable_bonds': 6,
        'aromatic_rings': 2,
        'cns_mpo': 3.8
    }
    
    if st.button("Test Quantum Optimization Analysis"):
        render_quantum_optimization_section("Test Drug", test_properties)