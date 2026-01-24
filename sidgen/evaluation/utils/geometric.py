"""Ported and merged geometric evaluation utilities from MolCRAFT."""

import collections
from typing import Tuple, Sequence, Dict, Optional
import numpy as np
from scipy import spatial as sci_spatial
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

# Dependency from core.datasets.utils
BOND_TYPES = {
    Chem.rdchem.BondType.SINGLE: 1,
    Chem.rdchem.BondType.DOUBLE: 2,
    Chem.rdchem.BondType.TRIPLE: 3,
    Chem.rdchem.BondType.AROMATIC: 4,
}

# --- Bond Length Constants and Utils ---
BondType = Tuple[int, int, int]  # (atomic_num, atomic_num, bond_type)
BondLengthData = Tuple[BondType, float]
BondLengthProfile = Dict[BondType, np.ndarray]

BOND_LENGTH_TYPES = frozenset((
    (6, 6, 1), (6, 6, 4), (6, 8, 1), (6, 7, 1), (6, 7, 4),
))
BOND_LENGTH_BINS = np.arange(1.1, 1.700001, 0.005)

def _bond_str(bond_type: int) -> str:
    return {1: '', 2: '=', 3: '#', 4: ':'}.get(bond_type, '')

def _atom_str(atomic_num) -> str:
    return Chem.GetPeriodicTable().GetElementSymbol(atomic_num)

def _bond_type_str(bond_type: BondType) -> str:
    atom1, atom2, bond_category = bond_type
    return f'{_atom_str(atom1)}{_bond_str(bond_category)}{_atom_str(atom2)}'

def _format_bond_type(bond_type: BondType) -> BondType:
    atom1, atom2, bond_category = bond_type
    if atom1 > atom2:
        atom1, atom2 = atom2, atom1
    return atom1, atom2, bond_category

def bond_distance_from_mol(mol):
    pos = mol.GetConformer().GetPositions()
    pdist = pos[None, :] - pos[:, None]
    pdist = np.sqrt(np.sum(pdist ** 2, axis=-1))
    all_distances = []
    for bond in mol.GetBonds():
        s_sym = bond.GetBeginAtom().GetAtomicNum()
        e_sym = bond.GetEndAtom().GetAtomicNum()
        s_idx, e_idx = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        _type = BOND_TYPES.get(bond.GetBondType(), 1)
        distance = pdist[s_idx, e_idx]
        bond_type = _format_bond_type((s_sym, e_sym, _type))
        all_distances.append((bond_type, distance))
    return all_distances

# --- Bond Angle Constants and Utils ---
BondAngleType = Tuple[int, int, int, int, int]
BondAngleData = Tuple[BondAngleType, float]
BondAngleProfile = Dict[BondAngleType, np.ndarray]

BOND_ANGLE_TYPES = frozenset((
    (6, 1, 6, 1, 6), (6, 4, 6, 4, 6), (6, 1, 6, 1, 8),
))
BOND_ANGLE_BINS = np.arange(100, 140.01, 0.25)

def _format_angle_type(angle_type: BondAngleType) -> BondAngleType:
    atom1, bond1_type, atom2, bond2_type, atom3 = angle_type
    if atom1 > atom3:
        atom1, atom3 = atom3, atom1
        bond1_type, bond2_type = bond2_type, bond1_type
    return atom1, bond1_type, atom2, bond2_type, atom3

def _angle_type_str(angle_type: BondAngleType) -> str:
    atom1, b1, atom2, b2, atom3 = angle_type
    return f'{_atom_str(atom1)}{_bond_str(b1)}{_atom_str(atom2)}{_bond_str(b2)}{_atom_str(atom3)}'

def bond_angle_from_mol(mol):
    bond_angles = []
    for bond1 in mol.GetBonds():
        atom1 = bond1.GetBeginAtom()
        atom2 = bond1.GetEndAtom()
        for bond2 in atom2.GetBonds():
            atom3 = bond2.GetOtherAtom(atom2)
            if atom3.GetIdx() == atom1.GetIdx(): continue
            try:
                angle = rdMolTransforms.GetAngleDeg(mol.GetConformer(), 
                    atom1.GetIdx(), atom2.GetIdx(), atom3.GetIdx())
                b1_t = BOND_TYPES.get(bond1.GetBondType(), 1)
                b2_t = BOND_TYPES.get(bond2.GetBondType(), 1)
                angle_type = _format_angle_type((atom1.GetAtomicNum(), b1_t, atom2.GetAtomicNum(), b2_t, atom3.GetAtomicNum()))
                bond_angles.append((angle_type, angle))
            except: pass
    return bond_angles

# --- Torsion Angle Constants and Utils ---
TorsionType = Tuple[int, int, int, int, int, int, int]
TorsionData = Tuple[TorsionType, float]
TorsionProfile = Dict[TorsionType, np.ndarray]

TORSION_ANGLE_TYPES = frozenset((
    (6, 1, 6, 1, 6, 1, 6), (6, 4, 6, 4, 6, 4, 6),
))
TORSION_ANGLE_BINS = np.arange(-180, 181, 3)

def _format_torsion_type(torsion_type: TorsionType) -> Tuple[TorsionType, bool]:
    atom1, b1, atom2, b2, atom3, b3, atom4 = torsion_type
    reverse = False
    if atom1 > atom4 or (atom1 == atom4 and atom2 > atom3):
        atom1, atom2, atom3, atom4 = atom4, atom3, atom2, atom1
        b1, b3 = b3, b1
        reverse = True
    return (atom1, b1, atom2, b2, atom3, b3, atom4), reverse

def _torsion_type_str(torsion_type: TorsionType) -> str:
    a1, b1, a2, b2, a3, b3, a4 = torsion_type
    return f'{_atom_str(a1)}{_bond_str(b1)}{_atom_str(a2)}{_bond_str(b2)}{_atom_str(a3)}{_bond_str(b3)}{_atom_str(a4)}'

def torsion_angle_from_mol(mol):
    torsion_angles = []
    for bond1 in mol.GetBonds():
        a1, a2 = bond1.GetBeginAtom(), bond1.GetEndAtom()
        for bond2 in a2.GetBonds():
            a3 = bond2.GetOtherAtom(a2)
            if a3.GetIdx() == a1.GetIdx(): continue
            for bond3 in a3.GetBonds():
                a4 = bond3.GetOtherAtom(a3)
                if a4.GetIdx() == a2.GetIdx(): continue
                try:
                    angle = rdMolTransforms.GetDihedralDeg(mol.GetConformer(), a1.GetIdx(), a2.GetIdx(), a3.GetIdx(), a4.GetIdx())
                    b1_t, b2_t, b3_t = [BOND_TYPES.get(b.GetBondType(), 1) for b in [bond1, bond2, bond3]]
                    t_type, rev = _format_torsion_type((a1.GetAtomicNum(), b1_t, a2.GetAtomicNum(), b2_t, a3.GetAtomicNum(), b3_t, a4.GetAtomicNum()))
                    if rev: angle = -angle
                    torsion_angles.append((t_type, angle))
                except: pass
    return torsion_angles

# --- General JSD Evaluation ---
def get_distribution(data, bins):
    return np.histogram(data, bins=bins, density=True)[0]

def eval_geometric_v_reference(mol_list, ref_profiles: Dict):
    """Evaluates JS Divergence of geometric distributions against a reference."""
    metrics = {}
    
    # Implementation depends on ref_profiles format from MolCRAFT's precomputed values if provided
    # For now, we provide the extraction methods.
    return metrics
