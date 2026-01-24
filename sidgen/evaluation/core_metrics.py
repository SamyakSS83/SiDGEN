import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED
from typing import List, Optional, Set, Dict
from sidgen.evaluation.utils import sascorer, scoring_func, geometric

def validate_smiles(smiles: str) -> Optional[str]:
    """Validates a SMILES string and returns canonical SMILES if valid."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            # Basic sanitization check
            Chem.SanitizeMol(mol)
            return Chem.MolToSmiles(mol, canonical=True)
    except:
        pass
    return None

def calculate_validity(smiles_list: List[str]) -> float:
    valid_count = sum(1 for s in smiles_list if validate_smiles(s) is not None)
    return valid_count / len(smiles_list) if smiles_list else 0.0

def calculate_uniqueness(smiles_list: List[str]) -> float:
    valid_smiles = [s for s in (validate_smiles(s) for s in smiles_list) if s is not None]
    if not valid_smiles:
        return 0.0
    return len(set(valid_smiles)) / len(valid_smiles)

def calculate_novelty(gen_smiles: List[str], train_smiles_set: Set[str]) -> float:
    valid_gen = [s for s in (validate_smiles(s) for s in gen_smiles) if s is not None]
    if not valid_gen:
        return 0.0
    novel_count = sum(1 for s in set(valid_gen) if s not in train_smiles_set)
    return novel_count / len(set(valid_gen))

def calculate_diversity(smiles_list: List[str], n_samples: int = 1000) -> float:
    """Calculates internal diversity (1 - average Tanimoto similarity)."""
    valid_smiles = [s for s in (validate_smiles(s) for s in smiles_list) if s is not None]
    if len(valid_smiles) < 2:
        return 0.0
    
    # Subsample if too many
    if len(valid_smiles) > n_samples:
        indices = np.random.choice(len(valid_smiles), n_samples, replace=False)
        valid_smiles = [valid_smiles[i] for i in indices]
        
    mols = [Chem.MolFromSmiles(s) for s in valid_smiles]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols if m]
    
    similarities = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sim = Chem.DataStructs.TanimotoSimilarity(fps[i], fps[j])
            similarities.append(sim)
            
    return 1.0 - np.mean(similarities) if similarities else 0.0

def get_high_fidelity_metrics(mol: Chem.Mol) -> Dict:
    """Calculates all MolCRAFT-style metrics for a single RDKit molecule."""
    return scoring_func.get_chem(mol)

def get_geometric_metrics(mol: Chem.Mol) -> Dict:
    """Extracts geometric data for JS Divergence comparison."""
    return {
        'bond_lengths': geometric.bond_distance_from_mol(mol),
        'bond_angles': geometric.bond_angle_from_mol(mol),
        'torsion_angles': geometric.torsion_angle_from_mol(mol),
    }

def get_all_metrics_report(gen_smiles: List[str], train_smiles_set: Optional[Set[str]] = None) -> Dict:
    """Entry point for full evaluation report."""
    valid_smiles = [s for s in (validate_smiles(s) for s in gen_smiles) if s is not None]
    valid_mols = [Chem.MolFromSmiles(s) for s in valid_smiles]
    
    basic_metrics = {
        "validity": calculate_validity(gen_smiles),
        "uniqueness": calculate_uniqueness(gen_smiles),
        "internal_diversity": calculate_diversity(valid_smiles),
    }
    
    if train_smiles_set is not None:
        basic_metrics["novelty"] = calculate_novelty(valid_smiles, train_smiles_set)
        
    # High-fidelity metrics from MolCRAFT
    chem_results = [get_high_fidelity_metrics(m) for m in valid_mols if m]
    if chem_results:
        # Aggregate mean values
        for key in ['qed', 'sa', 'logp', 'lipinski']:
            vals = [r[key] for r in chem_results if key in r]
            if vals:
                basic_metrics[f'{key}_mean'] = float(np.mean(vals))
                basic_metrics[f'{key}_std'] = float(np.std(vals))
        
        # Ring size distribution
        ring_sizes = [r['ring_size'] for r in chem_results]
        # (Could add more detailed ring analysis here)

    return basic_metrics
