import os
import subprocess
import tempfile
import logging
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation
from vina import Vina

logger = logging.getLogger(__name__)

class DockingHandler:
    """Enhanced docking handler using MolCRAFT's logic for Vina integration."""
    
    def __init__(self, vina_path: str = "vina", cpu: int = 4):
        self.vina_path = vina_path
        self.cpu = cpu

    def prepare_ligand(self, mol: Chem.Mol, output_pdbqt: str) -> bool:
        """Prepares ligand using Meeko, including H-addition and embedding if needed."""
        try:
            # Ensure 3D coordinates
            if mol.GetNumConformers() == 0:
                mol = Chem.AddHs(mol)
                AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
            
            preparer = MoleculePreparation()
            preparer.prepare(mol)
            preparer.write_pdbqt_file(output_pdbqt)
            return True
        except Exception as e:
            logger.error(f"Meeko preparation failed: {e}")
            return False

    def run_vina(self, 
                 receptor_pdbqt: str, 
                 ligand_pdbqt: str, 
                 center: Tuple[float, float, float], 
                 size: Tuple[float, float, float],
                 exhaustiveness: int = 8) -> Optional[float]:
        """Runs Vina via its Python API for tighter integration."""
        try:
            v = Vina(sf_name='vina', cpu=self.cpu, verbosity=0)
            v.set_receptor(receptor_pdbqt)
            v.set_ligand_from_file(ligand_pdbqt)
            v.compute_vina_maps(center=center, box_size=size)
            
            # Perform docking
            v.dock(exhaustiveness=exhaustiveness, n_poses=1)
            energies = v.energies(n_poses=1)
            
            if energies and len(energies) > 0:
                return float(energies[0][0])
        except Exception as e:
            logger.error(f"Vina docking failed: {e}")
        return None

    def run_docking_pipeline(self, 
                             smiles: str, 
                             protein_pdbqt: str, 
                             center: Optional[Tuple[float, float, float]] = None,
                             size: Tuple[float, float, float] = (20.0, 20.0, 20.0),
                             exhaustiveness: int = 8) -> Optional[float]:
        """Full pipeline: SMILES -> PDBQT -> Vina -> Score."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
            
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            ligand_pdbqt = tmp_path / "ligand.pdbqt"
            
            if not self.prepare_ligand(mol, str(ligand_pdbqt)):
                return None
            
            # If center not provided, try to use molecule centroid (not ideal for docking)
            if center is None:
                # This should ideally come from the receptor's known pocket
                mol_3d = Chem.AddHs(mol)
                AllChem.EmbedMolecule(mol_3d, AllChem.ETKDGv3())
                pos = mol_3d.GetConformer(0).GetPositions()
                center = tuple(np.mean(pos, axis=0))

            return self.run_vina(protein_pdbqt, str(ligand_pdbqt), center, size, exhaustiveness)
