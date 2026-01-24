#!/usr/bin/env python3
"""Dock generated ligands with AutoDock Vina and compute enrichment metrics.

Prereqs: RDKit, meeko, vina, scikit-learn, pandas, numpy.

Usage example:
  python scripts/dock_enrichment.py \
    --gen_dir results/eval/20250916_180114/generated \
    --receptor_dir data/receptors \
    --vina_cfg_dir data/vina_cfg \
    --actives_dir data/clean_ligands \
    --decoys_dir data/bindingdb \
    --out_dir results/eval/20250916_180114/reports/docking_enrichment

The script will only process targets for which both `<target>.pdbqt` and `<target>.txt` exist.
"""
from pathlib import Path
import argparse
import json
import math
import sys
import time
from typing import List, Dict, Optional

import numpy as np
import shutil
import tempfile
import subprocess

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except Exception as e:
    print('RDKit required:', e)
    sys.exit(2)

# vina/meeko imports deferred to runtime to allow graceful error messages


def read_smiles_csv(fp: Path) -> List[str]:
    import pandas as pd
    if not fp.exists():
        return []
    try:
        df = pd.read_csv(fp)
        col = 'SMILES' if 'SMILES' in df.columns else df.columns[0]
        return [str(s).strip() for s in df[col].astype(str).tolist() if s and str(s) != '.']
    except Exception:
        return [l.strip().split()[0] for l in fp.read_text().splitlines() if l.strip()]


# def prepare_ligand_pdbqt(smiles: str, out_fp: Path) -> bool:
#     try:
#         from meeko import MoleculePreparation, PDBQTWriterLegacy
#     except Exception as e:
#         print('[WARN] meeko not available for ligand prep:', e)
#         return False
#     # def _attempt_writer_write(writer, obj, out_fp: Path) -> bool:
#     #     """Try multiple possible writer methods. Return True on success."""
#     #     # common candidate method names in different meeko versions
#     #     candidates = [
#     #         'write_to_file', 'write', 'write_pdbqt', 'get_pdbqt', 'get_pdbqt_string',
#     #         'write_string', 'to_string', '__call__', 'write_from_polymer', 'write_string_from_polymer', 'write_from_molecule'
#     #     ]
#     #     exceptions = []
#     #     for name in candidates:
#     #         if hasattr(writer, name):
#     #             fn = getattr(writer, name)
#     #             if not callable(fn):
#     #                 continue
#     #             try:
#     #                 # try calling with (obj, out_path) first
#     #                 try:
#     #                     res = fn(obj, out_fp.as_posix())
#     #                 except TypeError:
#     #                     # try other common signatures
#     #                     tried = False
#     #                     try:
#     #                         res = fn(obj)
#     #                         tried = True
#     #                     except TypeError as e1:
#     #                         exceptions.append((name, 'fn(obj) TypeError: ' + str(e1)))
#     #                     if not tried:
#     #                         try:
#     #                             # some writers take only a path
#     #                             res = fn(out_fp.as_posix())
#     #                             tried = True
#     #                         except TypeError as e2:
#     #                             exceptions.append((name, 'fn(path) TypeError: ' + str(e2)))
#     #                     if not tried:
#     #                         try:
#     #                             # try no-arg call
#     #                             res = fn()
#     #                             tried = True
#     #                         except Exception as e3:
#     #                             exceptions.append((name, 'fn() Exception: ' + str(e3)))
#     #                 # if a string is returned, write it
#     #                 if isinstance(res, (str, bytes)) and res:
#     #                     if isinstance(res, bytes):
#     #                         out_fp.write_bytes(res)
#     #                     else:
#     #                         out_fp.write_text(res)
#     #                 # assume success if no exception
#     #                 return True
#     #             except Exception:
#     #                 exceptions.append((name, str(sys.exc_info()[1])))
#     #                 continue
#     #     # last resort: try any public callable attribute
#     #     for name in dir(writer):
#     #         if name.startswith('_'):
#     #             continue
#     #         attr = getattr(writer, name)
#     #         if callable(attr):
#     #             try:
#     #                 res = attr(obj)
#     #                 if isinstance(res, str) and res.strip():
#     #                     out_fp.write_text(res)
#     #                     return True
#     #             except Exception:
#     #                 exceptions.append((name, str(sys.exc_info()[1])))
#     #                 continue
#     #     # give debug info
#     #     try:
#     #         methods = [n for n in dir(writer) if not n.startswith('_')]
#     #         print('[WARN] writer methods:', methods[:20])
#     #         # write debug log of exceptions for this writer
#     #         try:
#     #             log_fp = Path.cwd() / 'ligand_prep_failures.log'
#     #             with open(log_fp, 'a') as lf:
#     #                 lf.write('--- writer failure ---\n')
#     #                 lf.write('out_fp: ' + out_fp.as_posix() + '\n')
#     #                 lf.write('methods: ' + ','.join(methods) + '\n')
#     #                 for nm, ex in exceptions[:50]:
#     #                     lf.write(f'{nm}: {ex}\n')
#     #                 lf.write('\n')
#     #         except Exception:
#     #             pass
#     #     except Exception:
#     #         pass
#     #     return False
#     def _attempt_writer_write(writer, obj, out_fp: Path) -> bool:
#         """
#         Try explicit writer methods in a sensible order, and accept returned
#         str/bytes as PDBQT content to write to disk.
#         `obj` may be an RDKit Mol or a Meeko prepared object (mol_set). We try both.
#         """
#         tried = []
#         def _write_and_persist(res):
#             if isinstance(res, bytes):
#                 out_fp.write_bytes(res)
#                 return True
#             if isinstance(res, str):
#                 if res.strip():
#                     out_fp.write_text(res)
#                     return True
#             # some writers return None but write to a path argument — handled below
#             return False

#         # candidate method names and call patterns to try (ordered)
#         candidates = [
#             # (method_name, call_style)
#             # call_style: 0 -> fn(obj, path), 1 -> fn(path), 2 -> fn(obj), 3 -> fn()
#             ('write_to_file', 0),
#             ('write', 0),
#             ('write_pdbqt', 0),
#             ('write_from_molecule', 0),
#             ('write_from_polymer', 0),
#             ('write_string_from_polymer', 2),
#             ('write_string', 2),
#             ('get_pdbqt', 2),
#             ('get_pdbqt_string', 2),
#             ('to_string', 2),
#             ('__call__', 2),
#         ]

#         # try both the original obj and, if available, its inner mol_set-like attribute
#         objs_to_try = [obj]
#         # if obj has attribute like 'mol_set' or 'molecule' try those too
#         for attr in ('mol_set', 'molecule', 'mol'):
#             if hasattr(obj, attr):
#                 try:
#                     inner = getattr(obj, attr)
#                     if inner is not None:
#                         objs_to_try.append(inner)
#                 except Exception:
#                     pass

#         exceptions = []
#         for name, style in candidates:
#             if not hasattr(writer, name):
#                 continue
#             fn = getattr(writer, name)
#             if not callable(fn):
#                 continue
#             for this_obj in objs_to_try:
#                 try:
#                     if style == 0:
#                         # many writers accept (obj, path)
#                         try:
#                             res = fn(this_obj, out_fp.as_posix())
#                         except TypeError:
#                             # maybe (path, obj) (rare) or (path) only; try path only
#                             try:
#                                 res = fn(out_fp.as_posix())
#                             except TypeError:
#                                 res = fn(this_obj)
#                     elif style == 1:
#                         res = fn(out_fp.as_posix())
#                     elif style == 2:
#                         res = fn(this_obj)
#                     else:
#                         res = fn()
#                     # if writer wrote directly to disk and returned None, check file
#                     if out_fp.exists() and out_fp.stat().st_size > 0:
#                         return True
#                     # if a string/bytes returned, persist it
#                     if _write_and_persist(res):
#                         return True
#                     # sometimes writer returns an object that can be stringified
#                     if res is not None:
#                         try:
#                             s = str(res)
#                             if s.strip():
#                                 out_fp.write_text(s)
#                                 return True
#                         except Exception:
#                             pass
#                 except Exception as e:
#                     exceptions.append((name, repr(e)))
#                     continue

#         # Last-resort: try any public callable attribute that accepts obj or returns a string
#         for name in dir(writer):
#             if name.startswith('_'):
#                 continue
#             try:
#                 attr = getattr(writer, name)
#                 if not callable(attr):
#                     continue
#                 # avoid re-trying methods we already attempted
#                 if any(name == c[0] for c in candidates):
#                     continue
#                 try:
#                     # try calling with object
#                     res = attr(obj)
#                     if _write_and_persist(res):
#                         return True
#                     if out_fp.exists() and out_fp.stat().st_size > 0:
#                         return True
#                 except TypeError:
#                     # try without args
#                     try:
#                         res = attr()
#                         if _write_and_persist(res):
#                             return True
#                         if out_fp.exists() and out_fp.stat().st_size > 0:
#                             return True
#                     except Exception:
#                         pass
#                 except Exception:
#                     pass
#             except Exception:
#                 pass

#         # debug: print a short summary to help diagnosing further
#         try:
#             methods = [n for n in dir(writer) if not n.startswith('_')]
#             print('[WARN] writer methods (sample):', methods[:40])
#             log_fp = Path.cwd() / 'ligand_prep_failures.log'
#             with open(log_fp, 'a') as lf:
#                 lf.write('--- writer failure ---\n')
#                 lf.write('out_fp: ' + out_fp.as_posix() + '\n')
#                 lf.write('methods: ' + ','.join(methods) + '\n')
#                 for nm, ex in exceptions[:200]:
#                     lf.write(f'{nm}: {ex}\n')
#                 lf.write('\n')
#         except Exception:
#             pass

#         return False

#     try:
#         m = Chem.MolFromSmiles(smiles)
#         if m is None:
#             return False
#         m = Chem.AddHs(m)
#         AllChem.EmbedMolecule(m, AllChem.ETKDG())
#         try:
#             AllChem.UFFOptimizeMolecule(m)
#         except Exception:
#             pass
#         prep = MoleculePreparation()
#         mol_set = None
#         try:
#             mol_set = prep.prepare(m)
#         except Exception:
#             # fallback: try writing the molecule without Meeko prepare
#             # try writing with various writer APIs
#             ok = False
#             try:
#                 try:
#                     writer = PDBQTWriterLegacy(out_fp.as_posix())
#                     ok = _attempt_writer_write(writer, m, out_fp)
#                     try:
#                         writer.close()
#                     except Exception:
#                         pass
#                 except TypeError:
#                     writer = PDBQTWriterLegacy()
#                     ok = _attempt_writer_write(writer, m, out_fp)
#                     try:
#                         writer.close()
#                     except Exception:
#                         pass
#             except Exception as e:
#                 print('[WARN] ligand fallback write failed:', e)
#                 return False
#             if ok:
#                 return True
#             # if writer fallbacks didn't work, try Meeko CLI (mk_prepare_ligand) as last resort
#             try:
#                 cli_candidates = ['mk_prepare_ligand.py', 'mk_prepare_ligand', 'meeko-mk-prepare-ligand']
#                 script = None
#                 for c in cli_candidates:
#                     p = shutil.which(c)
#                     if p:
#                         script = p
#                         break
#                 if script:
#                     # write temporary SDF
#                     with tempfile.TemporaryDirectory() as td:
#                         tmp_sdf = Path(td) / 'm.sdf'
#                         try:
#                             w = Chem.SDWriter(tmp_sdf.as_posix())
#                             w.write(m)
#                             w.close()
#                         except Exception:
#                             pass
#                         if not tmp_sdf.exists():
#                             raise RuntimeError('could not write temporary sdf')
#                         # call CLI
#                         cmd = [script, '-i', tmp_sdf.as_posix(), '-o', out_fp.as_posix()]
#                         res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
#                         if res.returncode == 0 and out_fp.exists():
#                             return True
#                         # try with python -m entry if script is not an executable
#                         pycmd = ['python3', script, '-i', tmp_sdf.as_posix(), '-o', out_fp.as_posix()]
#                         res2 = subprocess.run(pycmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
#                         if res2.returncode == 0 and out_fp.exists():
#                             return True
#                 else:
#                     print('[WARN] meeko CLI not found on PATH; cannot fallback to mk_prepare_ligand')
#             except Exception as e:
#                 print('[WARN] meeko CLI fallback failed:', e)
#             print('[WARN] ligand fallback write did not succeed for SMILES', smiles)
#             return False
#         # normal path: have mol_set
#         if mol_set is None:
#             print('[WARN] mol_set not available after prepare; skipping SMILES', smiles)
#             return False
#         try:
#             ok = False
#             try:
#                 writer = PDBQTWriterLegacy(out_fp.as_posix())
#                 ok = _attempt_writer_write(writer, mol_set, out_fp)
#                 try:
#                     writer.close()
#                 except Exception:
#                     pass
#             except TypeError:
#                 writer = PDBQTWriterLegacy()
#                 ok = _attempt_writer_write(writer, mol_set, out_fp)
#                 try:
#                     writer.close()
#                 except Exception:
#                     pass
#             if ok:
#                 return True
#             else:
#                 print('[WARN] ligand prep write failed for SMILES', smiles, 'writer attempts returned False')
#                 return False
#         except Exception as e:
#             print('[WARN] ligand prep write failed for SMILES', smiles, e)
#             return False
#     except Exception as e:
#         print('[WARN] ligand prep failed for SMILES', smiles, e)
#         return False


def prepare_ligand_pdbqt(smiles: str, out_fp: Path) -> bool:
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem
    from rdkit.Chem import AllChem

    # Convert SMILES -> RDKit Mol
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return False
    m = Chem.AddHs(m)
    try:
        AllChem.EmbedMolecule(m, AllChem.ETKDG())
    except Exception:
        return False
    try:
        AllChem.UFFOptimizeMolecule(m)
    except Exception:
        pass

    # Prepare with Meeko
    preparator = MoleculePreparation()
    # some versions allow preparator(m) shorthand
    try:
        mol_setups = preparator.prepare(m)
    except Exception as e:
        print(f'[WARN] Meeko prepare() failed for SMILES {smiles}: {e}')
        return False

    if not mol_setups:
        print(f'[WARN] Meeko prepare() yielded no setups for SMILES {smiles}')
        return False

    # Use the first setup (or iterate all if setups >1, depending on if you want multiple conformers)
    setup = mol_setups[0]

    # Use write_string
    try:
        pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(setup)
    except Exception as e:
        print(f'[WARN] write_string threw exception for SMILES {smiles}: {e}')
        return False

    if not is_ok or not pdbqt_string:
        print(f'[WARN] write_string failed for SMILES {smiles}: ok={is_ok}, error: {error_msg}')
        return False

    # Write to file
    try:
        out_fp.write_text(pdbqt_string)
    except Exception as e:
        print(f'[WARN] writing pdbqt file for SMILES {smiles} failed: {e}')
        return False

    return True

def read_vina_cfg(cfg_fp: Path) -> Dict[str, float]:
    cfg = {}
    with open(cfg_fp) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('=') if '=' in line else line.split()
            if len(parts) >= 2:
                key = parts[0].strip()
                val = parts[-1].strip()
                try:
                    cfg[key] = float(val)
                except Exception:
                    pass
    required = ['center_x', 'center_y', 'center_z', 'size_x', 'size_y', 'size_z']
    for r in required:
        if r not in cfg:
            raise ValueError(f'Vina cfg missing {r} in {cfg_fp}')
    return cfg


def locate_receptor_and_cfg(target: str, rec_dir: Path, cfg_dir: Path) -> (Optional[Path], Optional[Path]):
    """Try to find the receptor PDBQT (or sanitized PDB) and vina cfg for a target.

    This is forgiving: it accepts filenames like `<target>.pdbqt`,
    `<target>.pdbqt.pdbqt`, `<target>.san.pdb`, `<target>.pdb` and picks the
    most appropriate file. For cfg it looks for `<target>.txt` or any
    `{target}*.txt`.
    """
    # receptor priority list
    exts = ['.pdbqt', '.pdbqt.pdbqt', '.san.pdb', '.pdb']
    # exact matches first
    for e in exts:
        cand = rec_dir / f"{target}{e}"
        if cand.exists():
            return cand, _find_cfg_for_target(target, cfg_dir)
    # glob-fallback: any file starting with target
    for fp in sorted(rec_dir.glob(f"{target}*")):
        if fp.is_file():
            # accept common receptor-like extensions
            if fp.suffix in {'.pdbqt', '.pdb', '.pdbqt.pdbqt'} or fp.name.endswith('.san.pdb'):
                return fp, _find_cfg_for_target(target, cfg_dir)
    return None, _find_cfg_for_target(target, cfg_dir)


def _find_cfg_for_target(target: str, cfg_dir: Path) -> Optional[Path]:
    # prefer exact .txt
    cand = cfg_dir / f"{target}.txt"
    if cand.exists():
        return cand
    # try other txt-like configs
    for fp in sorted(cfg_dir.glob(f"{target}*.txt")):
        if fp.is_file():
            return fp
    # try .cfg
    cand2 = cfg_dir / f"{target}.cfg"
    if cand2.exists():
        return cand2
    for fp in sorted(cfg_dir.glob(f"{target}*.cfg")):
        if fp.is_file():
            return fp
    return None


def load_gene_to_pdb_map() -> Dict[str, str]:
    """Load a simple gene -> pdb id mapping from paper/tables/selected_targets_benchmark.csv if present."""
    mapping = {}
    csvp = Path(__file__).parent.parent / 'paper' / 'tables' / 'selected_targets_benchmark.csv'
    if not csvp.exists():
        return mapping
    try:
        text = csvp.read_text()
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith('Name') or line.startswith('```'):
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 6:
                gene = parts[0]
                pdb = parts[5]
                if gene and pdb:
                    mapping[gene] = pdb
    except Exception:
        pass
    return mapping


def collect_smiles_from_crossdock(pdbid: str) -> List[str]:
    """Try to read ligand SMILES from data/CrossDocked2020/<pdbid>/ with common extensions."""
    out = []
    root = Path('data') / 'CrossDocked2020' / pdbid
    if not root.exists():
        return out
    # look for .smi/.smiles/.sdf
    for fp in sorted(root.glob('*')):
        if not fp.is_file():
            continue
        name = fp.name.lower()
        try:
            if name.endswith('.smi') or name.endswith('.smiles') or name.endswith('.txt'):
                for l in fp.read_text().splitlines():
                    if not l.strip():
                        continue
                    out.append(l.strip().split()[0])
            elif name.endswith('.sdf'):
                try:
                    suppl = Chem.SDMolSupplier(fp.as_posix())
                    for m in suppl:
                        if m:
                            out.append(Chem.MolToSmiles(m))
                except Exception:
                    pass
        except Exception:
            continue
    # dedupe while preserving order
    seen = set()
    res = []
    for s in out:
        if s and s not in seen:
            seen.add(s)
            res.append(s)
    return res


def get_actives_list(target: str, act_dir: Path, pdbid: Optional[str], crossdock_root: Path) -> List[str]:
    # try gene-named CSV in actives_dir
    cand = act_dir / f"{target}.csv"
    if cand.exists():
        sml = read_smiles_csv(cand)
        if sml:
            return sml
    # try gene-named .smi
    for ext in ('.smi', '.smiles', '.txt'):
        cand2 = act_dir / f"{target}{ext}"
        if cand2.exists():
            try:
                return [l.strip().split()[0] for l in cand2.read_text().splitlines() if l.strip()]
            except Exception:
                pass
    # try pdbid-named files in actives_dir
    if pdbid:
        cand = act_dir / f"{pdbid}.csv"
        if cand.exists():
            sml = read_smiles_csv(cand)
            if sml:
                return sml
        for ext in ('.smi', '.smiles', '.txt'):
            cand2 = act_dir / f"{pdbid}{ext}"
            if cand2.exists():
                try:
                    return [l.strip().split()[0] for l in cand2.read_text().splitlines() if l.strip()]
                except Exception:
                    pass
    # last resort: check CrossDocked2020 folder for pdbid ligands
    if pdbid and crossdock_root.exists():
        sml = collect_smiles_from_crossdock(pdbid)
        if sml:
            return sml
    return []


def extract_pdbid_from_receptor_fp(receptor_fp: Path) -> Optional[str]:
    if receptor_fp is None:
        return None
    name = receptor_fp.name
    # strip common suffixes
    for suf in ('.pdbqt.pdbqt', '.pdbqt', '.san.pdb', '.pdb'):
        if name.endswith(suf):
            name = name[: -len(suf)]
            break
    # after stripping, name should be pdb id like '5lwe' or '2r6w'
    name = name.strip()
    return name if name else None


def vina_score(receptor_pdbqt: Path, ligand_pdbqt: Path, cfg: Dict[str, float], exhaustiveness: int, num_poses: int) -> Optional[float]:
    try:
        from vina import Vina
    except Exception as e:
        print('[WARN] vina python package not available:', e)
        return None
    try:
        v = Vina(sf_name='vina')
        v.set_receptor(receptor_pdbqt.as_posix())
        v.set_ligand_from_file(ligand_pdbqt.as_posix())
        v.compute_vina_maps(center=[cfg['center_x'], cfg['center_y'], cfg['center_z']],
                            box_size=[cfg['size_x'], cfg['size_y'], cfg['size_z']])
        v.dock(exhaustiveness=exhaustiveness, n_poses=num_poses)
        scores = v.energies()
        if scores is None or len(scores) == 0:
            return None
        return float(scores[0, 0])
    except Exception as e:
        print('[WARN] vina docking error:', e)
        return None


def enrichment_metrics(scores: List[float], labels: List[int]) -> Dict[str, float]:
    try:
        from sklearn import metrics
    except Exception:
        print('[WARN] sklearn not available; returning empty metrics')
        return {}
    y_true = np.array(labels, dtype=int)
    y_score = -np.array(scores, dtype=float)
    out = {}
    try:
        out['roc_auc'] = float(metrics.roc_auc_score(y_true, y_score))
    except Exception:
        out['roc_auc'] = float('nan')
    try:
        out['pr_auc'] = float(metrics.average_precision_score(y_true, y_score))
    except Exception:
        out['pr_auc'] = float('nan')
    def ef_at(pct: float) -> float:
        n = len(y_true)
        k = max(1, int(math.ceil(pct * n)))
        idx = np.argsort(-y_score)[:k]
        found = y_true[idx].sum()
        Ra = y_true.mean()
        expected = k * Ra
        return float(found / max(1e-9, expected))
    for pct in [0.01, 0.02, 0.05]:
        out[f'EF@{int(pct*100)}%'] = ef_at(pct)
    # AUAC
    try:
        order = np.argsort(-y_score)
        y_ord = y_true[order]
        n = len(y_ord)
        n_act = max(1, int(y_ord.sum()))
        cum_hits = np.cumsum(y_ord)
        recall = cum_hits / n_act
        x = (np.arange(1, n + 1)) / n
        out['AUAC'] = float(np.trapz(recall, x))
    except Exception:
        out['AUAC'] = float('nan')
    return out


def rie_and_bedroc(y_true: np.ndarray, y_score: np.ndarray, alpha: float = 20.0) -> tuple[float, float]:
    n = len(y_true)
    n_active = int(y_true.sum())
    if n_active == 0 or n_active == n:
        return float('nan'), float('nan')
    order = np.argsort(-y_score)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    pos = ranks[y_true == 1]
    x = pos / n
    s = np.sum(np.exp(-alpha * x))
    rie = (alpha / (n_active * (1.0 - np.exp(-alpha)))) * s
    x_max = (np.arange(1, n_active + 1)) / n
    s_max = np.sum(np.exp(-alpha * x_max))
    rie_max = (alpha / (n_active * (1.0 - np.exp(-alpha)))) * s_max
    bedroc = (rie - 1.0) / (rie_max - 1.0) if rie_max > 1.0 else float('nan')
    return float(rie), float(bedroc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gen_dir', required=True)
    p.add_argument('--receptor_dir', required=True)
    p.add_argument('--vina_cfg_dir', required=True)
    p.add_argument('--actives_dir', default='data/clean_ligands')
    p.add_argument('--decoys_dir', default='data/bindingdb')
    p.add_argument('--out_dir', default=None)
    p.add_argument('--dock_subset', type=int, default=200)
    p.add_argument('--exhaustiveness', type=int, default=8)
    p.add_argument('--num_poses', type=int, default=1)
    p.add_argument('--bedroc_alpha', type=float, default=20.0, help='BEDROC alpha parameter')
    p.add_argument('--bootstrap_n', type=int, default=0, help='Bootstrap iterations for AUROC CI (0 to disable)')
    p.add_argument('--high_affinity_threshold', type=float, default=-7.0, help='Threshold (kcal/mol) for High Affinity % (score <= thr)')
    p.add_argument('--rmsd_threshold', type=float, default=2.0, help='Success rate RMSD threshold (Angstrom)')
    p.add_argument('--crossdocked_dir', default='data/CrossDocked2020', help='Root for reference ligands to compute RMSD (optional)')
    args = p.parse_args()

    gen_dir = Path(args.gen_dir)
    rec_dir = Path(args.receptor_dir)
    cfg_dir = Path(args.vina_cfg_dir)
    act_dir = Path(args.actives_dir)
    dec_dir = Path(args.decoys_dir)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = gen_dir.parent.parent / 'reports' / 'docking_enrichment'
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    tmp_dir = out_dir / 'tmp_ligands'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # load optional gene->pdb mapping to translate gene names (CCR9) to PDB ids (5lwe)
    gene2pdb = load_gene_to_pdb_map()
    crossdock_root = Path(args.crossdocked_dir)
    for gen_fp in sorted(gen_dir.glob('generated_*.csv')):
        target = gen_fp.stem.replace('generated_', '')
        receptor_fp, cfg_fp = locate_receptor_and_cfg(target, rec_dir, cfg_dir)
        # if missing, try to map gene->pdb id and retry
        if receptor_fp is None or cfg_fp is None:
            pdbid = gene2pdb.get(target)
            if pdbid:
                receptor_fp, cfg_fp = locate_receptor_and_cfg(pdbid, rec_dir, cfg_dir)
                if receptor_fp and cfg_fp:
                    print(f'[MAPPED] {target} -> {pdbid}; using receptor {receptor_fp} cfg {cfg_fp}')
            # last resort: check CrossDocked2020/{pdbid} folder for a cleaned pdb
            if (receptor_fp is None or cfg_fp is None) and pdbid and crossdock_root.exists():
                folder = crossdock_root / pdbid
                if folder.exists():
                    # prefer sanitized pdb in data/receptors named {pdbid}.san.pdb
                    receptor_fp = rec_dir / f"{pdbid}.san.pdb"
                    cfg_fp = _find_cfg_for_target(pdbid, cfg_dir)
        if receptor_fp is None or cfg_fp is None:
            print('[SKIP] Missing receptor or cfg for', target, '- looked in', rec_dir, 'and', cfg_dir)
            continue
        else:
            print('[FOUND] target', target, 'receptor:', receptor_fp, 'cfg:', cfg_fp)
        cfg = read_vina_cfg(cfg_fp)
        # read actives (try gene file, then pdbid-named files, then CrossDocked2020)
        pdbid_from_rec = extract_pdbid_from_receptor_fp(receptor_fp)
        actives = get_actives_list(target, act_dir, pdbid_from_rec, crossdock_root)
        if not actives:
            print('[WARN] No actives for', target, '(tried gene and pdbid)', 'pdbid:', pdbid_from_rec)
            continue
        # decoys: prefer decoys_dir/generated_<target>.csv else use other decoy pool
        decoys = []
        # prefer decoys named by gene, then by pdbid, then any pool
        decoys = []
        for name in [f'generated_{target}.csv', f'boltz_{target}.csv', f'{target}.csv']:
            cand = dec_dir / name
            if cand.exists():
                decoys = read_smiles_csv(cand)
                break
        if not decoys and pdbid_from_rec:
            for name in [f'generated_{pdbid_from_rec}.csv', f'boltz_{pdbid_from_rec}.csv', f'{pdbid_from_rec}.csv']:
                cand = dec_dir / name
                if cand.exists():
                    decoys = read_smiles_csv(cand)
                    break
        if not decoys and dec_dir.exists():
            for fp in sorted(dec_dir.glob('*.csv')):
                decoys.extend(read_smiles_csv(fp))
        # generated
        gen = read_smiles_csv(gen_fp)
        # subsample each bucket to dock_subset
        rng = np.random.default_rng(123)
        actives_sub = list(set(actives))
        if len(actives_sub) > args.dock_subset:
            actives_sub = list(rng.choice(actives_sub, size=args.dock_subset, replace=False))
        decoys_sub = list(dict.fromkeys(decoys))[:args.dock_subset]
        gen_sub = gen[:args.dock_subset]

        print('[DOCK] target', target, 'actives', len(actives_sub), 'decoys', len(decoys_sub), 'gen', len(gen_sub))

        scores = []
        labels = []
        smiles_list = []
        buckets = []
        # dock actives then decoys
        for label, bucket in [(1, actives_sub), (0, decoys_sub), (0, gen_sub)]:
            bname = 'active' if label == 1 else ('generated' if bucket is gen_sub else 'decoy')
            for i, smi in enumerate(bucket):
                lig_pdbqt = tmp_dir / f'{target}_{label}_{i}.pdbqt'
                ok = prepare_ligand_pdbqt(smi, lig_pdbqt)
                if not ok:
                    continue
                s = vina_score(receptor_fp, lig_pdbqt, cfg, args.exhaustiveness, args.num_poses)
                if s is None:
                    continue
                scores.append(s)
                labels.append(label)
                smiles_list.append(smi)
                buckets.append(bname)
        if len(scores) < 10 or len(set(labels)) < 2:
            print('[WARN] Not enough docked ligands for', target)
            continue
        metrics = enrichment_metrics(scores, labels)
        # RIE/BEDROC
        y_true = np.array(labels, dtype=int)
        y_score = -np.array(scores, dtype=float)
        rie, bed = rie_and_bedroc(y_true, y_score, alpha=args.bedroc_alpha)
        metrics['RIE@alpha'] = rie
        metrics['BEDROC@alpha'] = bed
        metrics['alpha'] = args.bedroc_alpha
        # Bootstrap CI for AUROC
        if args.bootstrap_n and metrics.get('roc_auc', None) is not None:
            rng = np.random.default_rng(123)
            try:
                from sklearn.metrics import roc_auc_score
                aucs = []
                n = len(y_true)
                for _ in range(args.bootstrap_n):
                    idx = rng.integers(0, n, size=n)
                    aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
                lo, hi = float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))
                metrics['roc_auc_ci'] = [lo, hi]
            except Exception:
                pass
        # Score statistics and high-affinity fraction per bucket and overall
        def stats(arr):
            a = np.array(arr, dtype=float)
            if a.size == 0:
                return {}
            return {
                'mean': float(np.mean(a)),
                'median': float(np.median(a)),
                'min': float(np.min(a)),
                'p10': float(np.percentile(a, 10)),
                'p90': float(np.percentile(a, 90)),
            }
        def high_aff_frac(arr, thr):
            a = np.array(arr, dtype=float)
            return float(np.mean(a <= thr)) if a.size else float('nan')
        score_stats = {'overall': stats(scores), 'high_affinity_pct': high_aff_frac(scores, args.high_affinity_threshold)}
        # per-bucket stats
        for b in ['active', 'decoy', 'generated']:
            bscores = [s for s, bb in zip(scores, buckets) if bb == b]
            if bscores:
                score_stats[b] = stats(bscores)
                score_stats[b]['high_affinity_pct'] = high_aff_frac(bscores, args.high_affinity_threshold)
        metrics['score_stats'] = score_stats
        # Property summaries (QED, SA, Lipinski) per bucket
        def compute_props(smiles_sub: List[str]):
            outp = {'qed_mean': float('nan'), 'sa_mean': float('nan'), 'lipinski_pct': float('nan')}
            try:
                from rdkit import Chem
                from rdkit.Chem import QED, Descriptors, rdMolDescriptors
                try:
                    import sascorer
                    def sa(m):
                        return float(sascorer.calculateScore(m))
                except Exception:
                    def sa(m):
                        return float(1.0 - QED.qed(m))
                qs, ss, ls = [], [], []
                for s in smiles_sub:
                    m = Chem.MolFromSmiles(s)
                    if not m:
                        continue
                    try:
                        qs.append(float(QED.qed(m)))
                        ss.append(sa(m))
                        mw = Descriptors.MolWt(m)
                        logp = Descriptors.MolLogP(m)
                        hbd = rdMolDescriptors.CalcNumHBD(m)
                        hba = rdMolDescriptors.CalcNumHBA(m)
                        lip_ok = (mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10)
                        ls.append(1.0 if lip_ok else 0.0)
                    except Exception:
                        continue
                if qs:
                    outp['qed_mean'] = float(np.mean(qs))
                if ss:
                    outp['sa_mean'] = float(np.mean(ss))
                if ls:
                    outp['lipinski_pct'] = float(np.mean(ls))
            except Exception:
                pass
            return outp
        prop_summary = {}
        prop_summary['overall'] = compute_props(smiles_list)
        for b in ['active', 'decoy', 'generated']:
            bsmiles = [s for s, bb in zip(smiles_list, buckets) if bb == b]
            if bsmiles:
                prop_summary[b] = compute_props(bsmiles)
        metrics['properties'] = prop_summary
        # Optional RMSD and success rate for actives (needs reference ligands and OpenBabel to convert poses)
        rmsd_info = {'n_evaluable': 0, 'success_rate_pct': float('nan'), 'rmsd_mean': float('nan'), 'rmsd_median': float('nan')}
        try:
            obabel = shutil.which('obabel') or shutil.which('obabel.exe')
            if obabel and crossdock_root.exists():
                # map reference ligands from CrossDocked SDFs
                ref_sdfs = list((crossdock_root / (extract_pdbid_from_receptor_fp(receptor_fp) or '')).glob('*.sdf'))
                ref_mols = []
                from rdkit import Chem
                for sdf in ref_sdfs:
                    try:
                        suppl = Chem.SDMolSupplier(sdf.as_posix(), removeHs=False)
                        for m in suppl:
                            if m:
                                ref_mols.append(m)
                    except Exception:
                        continue
                def best_ref_for_smiles(smi):
                    try:
                        m = Chem.MolFromSmiles(smi)
                        if not m or not ref_mols:
                            return None
                        from rdkit import DataStructs
                        from rdkit.Chem import AllChem
                        try:
                            from rdkit.Chem import rdFingerprintGenerator
                            gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
                            fp_of = lambda mol: gen.GetFingerprint(mol)
                        except Exception:
                            fp_of = lambda mol: AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                        fp = fp_of(m)
                        best = None
                        best_sim = -1.0
                        for rm in ref_mols:
                            sm = Chem.RemoveHs(Chem.Mol(rm))
                            try:
                                sim = DataStructs.TanimotoSimilarity(fp, fp_of(Chem.RemoveHs(Chem.MolFromSmiles(Chem.MolToSmiles(sm)))))
                            except Exception:
                                sim = 0.0
                            if sim > best_sim:
                                best_sim = sim
                                best = rm
                        return best
                    except Exception:
                        return None
                rmsds = []
                # We must re-dock and write poses to compute RMSD; do it for actives only
                from vina import Vina
                for smi, s, b in zip(smiles_list, scores, buckets):
                    if b != 'active':
                        continue
                    ref = best_ref_for_smiles(smi)
                    if ref is None:
                        continue
                    # Prepare ligand again
                    lig_pdbqt = tmp_dir / f'{target}_rmsd_tmp.pdbqt'
                    if not prepare_ligand_pdbqt(smi, lig_pdbqt):
                        continue
                    # Dock and write poses
                    try:
                        v = Vina(sf_name='vina')
                        v.set_receptor(receptor_fp.as_posix())
                        v.set_ligand_from_file(lig_pdbqt.as_posix())
                        v.compute_vina_maps(center=[cfg['center_x'], cfg['center_y'], cfg['center_z']],
                                            box_size=[cfg['size_x'], cfg['size_y'], cfg['size_z']])
                        v.dock(exhaustiveness=args.exhaustiveness, n_poses=1)
                        pose_pdbqt = tmp_dir / 'pose.pdbqt'
                        v.write_poses(pose_pdbqt.as_posix(), n_poses=1, overwrite=True)
                        pose_sdf = tmp_dir / 'pose.sdf'
                        # Convert using OpenBabel
                        res = subprocess.run([obabel, '-ipdbqt', pose_pdbqt.as_posix(), '-o', 'sdf', '-O', pose_sdf.as_posix(), '-d'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        if res.returncode != 0 or not pose_sdf.exists():
                            continue
                        # Load pose and compute RMSD to ref
                        psup = Chem.SDMolSupplier(pose_sdf.as_posix(), removeHs=False)
                        pose = psup[0] if psup and len(psup) > 0 else None
                        if pose is None:
                            continue
                        try:
                            from rdkit.Chem import rdMolAlign
                            rmsd_val = rdMolAlign.GetBestRMS(pose, ref)
                            if np.isfinite(rmsd_val):
                                rmsds.append(float(rmsd_val))
                        except Exception:
                            continue
                    except Exception:
                        continue
                if rmsds:
                    rmsd_info['n_evaluable'] = int(len(rmsds))
                    rmsd_info['rmsd_mean'] = float(np.mean(rmsds))
                    rmsd_info['rmsd_median'] = float(np.median(rmsds))
                    rmsd_info['success_rate_pct'] = float(100.0 * np.mean(np.array(rmsds) <= args.rmsd_threshold))
        except Exception:
            pass
        metrics['rmsd'] = rmsd_info
        metrics['n_scored'] = len(scores)
        metrics['n_actives'] = int(sum(1 for l in labels if l == 1))
        report[target] = metrics
        # write per-target raw results
        per_fp = out_dir / f'docking_scores_{target}.csv'
        with open(per_fp, 'w') as f:
            f.write('smiles,score,label,bucket\n')
            for smi, s, l, b in zip(smiles_list, scores, labels, buckets):
                # escape commas in smiles if any
                smi_safe = smi.replace(',', ';')
                f.write(f"{smi_safe},{s},{l},{b}\n")
        print('[DONE] target', target, 'metrics', metrics)

    with open(out_dir / 'docking_enrichment_summary.json', 'w') as f:
        json.dump(report, f, indent=2)
    print('Wrote summary to', out_dir / 'docking_enrichment_summary.json')

if __name__ == '__main__':
    main()
