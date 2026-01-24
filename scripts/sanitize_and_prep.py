#!/usr/bin/env python3
"""
Sanitize a PDB file for receptor preparation and optionally call mk_prepare_receptor.py

Usage:
  python scripts/sanitize_and_prep.py input.pdb output_prefix

This writes: output_prefix.san.pdb and if mk_prepare_receptor.py is on PATH,
attempts to write output_prefix.pdbqt
"""
import sys
from pathlib import Path
import shutil
import subprocess

def sanitize_pdb(src_path: Path, dst_path: Path):
    kept = 0
    with src_path.open('r') as inf, dst_path.open('w') as outf:
        for line in inf:
            if not line.strip():
                continue
            rec = line[:6]
            if rec not in ("ATOM  ", "HETATM"):
                continue
            # optionally skip HETATM (ligand) lines; keep only ATOM
            if rec == "HETATM":
                continue
            # strip altloc at column 16 (0-index 16)
            if len(line) > 16:
                line = line[:16] + ' ' + line[17:]
            # replace problematic residue names
            if len(line) >= 20:
                resname = line[17:20]
                if resname == 'MSE':
                    line = line[:17] + 'MET' + line[20:]
                elif resname == 'SEC':
                    line = line[:17] + 'CYS' + line[20:]
            # remove hydrogen atoms (atom name starts with H after column 12)
            atom_name_field = line[12:16]
            atom_name = atom_name_field.strip()
            if atom_name.startswith('H'):
                continue
            # replace element 'SE' if present in element columns (76-78)
            if len(line) >= 78:
                elem = line[76:78].strip()
                if elem.upper() == 'SE':
                    # replace with S to avoid RDKit selenium issues
                    line = line[:76] + ' S' + line[78:]
            outf.write(line)
            kept += 1
    return kept

def run_mk_prepare(san_pdb: Path, out_pdbqt: Path):
    mk = shutil.which('mk_prepare_receptor.py')
    if mk is None:
        return (False, 'mk_prepare_receptor.py not found on PATH')
    cmd = [mk, '-i', str(san_pdb), '-o', str(out_pdbqt), '-p', '-a', '--default_altloc', 'A', '--allow_bad_res']
    p = subprocess.run(cmd, capture_output=True, text=True)
    return (p.returncode == 0, p)

def main():
    if len(sys.argv) < 3:
        print('Usage: sanitize_and_prep.py input.pdb output_prefix', file=sys.stderr)
        sys.exit(2)
    src = Path(sys.argv[1])
    out_prefix = Path(sys.argv[2])
    san = out_prefix.with_suffix('.san.pdb')
    out_pdbqt = out_prefix.with_suffix('.pdbqt')
    kept = sanitize_pdb(src, san)
    print(f'[INFO] Wrote sanitized PDB to {san} (kept {kept} atom lines)')
    ok, res = run_mk_prepare(san, out_pdbqt)
    if ok:
        print(f'[OK] mk_prepare_receptor.py produced {out_pdbqt}')
        sys.exit(0)
    else:
        if isinstance(res, str):
            print(f'[WARN] {res}')
        else:
            print('[ERR] mk_prepare_receptor.py failed:')
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
        sys.exit(3)

if __name__ == '__main__':
    main()
