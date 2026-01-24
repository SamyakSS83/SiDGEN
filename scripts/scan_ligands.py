#!/usr/bin/env python3
"""Scan CrossDocked2020 per-target folders, parse ligands (.sdf/.mol2/.mol/.smi),
keep RDKit-parseable molecules, and write per-target CSVs of SMILES to
`data/clean_ligands/<target>.csv`.

This helps provide clean actives if docking preparation fails for some receptors.
"""
from pathlib import Path
import sys
import csv

try:
    from rdkit import Chem
except Exception:
    print('RDKit not installed; please install rdkit to run scan_ligands.py')
    sys.exit(2)

ROOT = Path('data') / 'CrossDocked2020'
OUT = Path('data') / 'clean_ligands'
OUT.mkdir(parents=True, exist_ok=True)

def scan_target_dir(tdir: Path):
    smiles = set()
    # SDF
    for sdf in tdir.glob('*.sdf'):
        suppl = Chem.SDMolSupplier(str(sdf), removeHs=False)
        for m in suppl:
            if m:
                try:
                    s = Chem.MolToSmiles(Chem.RemoveHs(m))
                    if s:
                        smiles.add(s)
                except Exception:
                    continue
    # MOL2 / MOL
    for mol in list(tdir.glob('*.mol2')) + list(tdir.glob('*.mol')):
        m = Chem.MolFromMol2File(str(mol), removeHs=False) if mol.suffix.lower() == '.mol2' else Chem.MolFromMolFile(str(mol), removeHs=False)
        if m:
            try:
                s = Chem.MolToSmiles(Chem.RemoveHs(m))
                if s:
                    smiles.add(s)
            except Exception:
                continue
    # SMILES / SMI files (one per line)
    for smif in tdir.glob('*.smi'):
        try:
            for line in smif.read_text().splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                cand = parts[0]
                m = Chem.MolFromSmiles(cand)
                if m:
                    smiles.add(Chem.MolToSmiles(m))
        except Exception:
            continue
    return sorted(smiles)


def main():
    if not ROOT.exists():
        print(f'No CrossDocked dir at {ROOT}; nothing to scan')
        return
    summary = {}
    for d in sorted([p for p in ROOT.iterdir() if p.is_dir()]):
        s = scan_target_dir(d)
        outp = OUT / f'{d.name}.csv'
        with open(outp, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['SMILES'])
            for sm in s:
                writer.writerow([sm])
        summary[d.name] = len(s)
        print(f'Wrote {outp} ({len(s)} SMILES)')
    print('Summary:', summary)

if __name__ == "__main__":
    main()
