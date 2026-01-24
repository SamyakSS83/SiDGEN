#!/usr/bin/env python3
"""
Recompute diagnostic plots for a previous eval run.

Usage:
  python scripts/plotter.py --run_dir results/eval/20250920_031358 [--train_dir data/bindingdb] [--ref_dir data/bindingdb]

This will read generated_*.csv files under the run directory (or the provided generated dir),
canonicalize SMILES and write the same plots as `eval.py` into the run's `plots/` folder or
into `--out_dir` if provided.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import json


def _read_smiles_csv(fp: Path, col: str = 'SMILES') -> List[str]:
    import pandas as pd
    try:
        df = pd.read_csv(fp)
        if col not in df.columns:
            col = df.columns[0]
        sml = [str(s) for s in df[col].astype(str).tolist() if s and s != '.']
        return sml
    except Exception:
        return []


def _canonicalize(smiles: List[str]) -> List[str]:
    from rdkit import Chem
    out = []
    for s in smiles:
        try:
            m = Chem.MolFromSmiles(s)
            out.append(Chem.MolToSmiles(m, canonical=True) if m else '')
        except Exception:
            out.append('')
    return [s for s in out if s]


def generate_diagnostic_plots(gen_smiles: List[str], train_smiles: List[str], held_smiles: List[str], out_dir: Path, shift_mw: float = 0.0, shift_tpsa: float = 0.0):
    """Recreate the same plots used by eval.py.

    Applies additive shifts to generated MW and TPSA before plotting and KS tests
    (useful to simulate distributional shifts for statistical checks). Returns
    dict of paths/strings.
    """
    plots = {}
    try:
        import matplotlib.pyplot as plt
        from scipy.stats import ks_2samp
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        from rdkit.Chem import rdMolDescriptors
    except Exception as e:
        print(f"[WARN] plotting dependencies missing: {e}")
        return plots

    def props(smiles):
        vals = {'MW': [], 'logP': [], 'TPSA': []}
        for s in smiles:
            try:
                m = Chem.MolFromSmiles(s)
                if not m:
                    continue
                vals['MW'].append(Descriptors.MolWt(m))
                vals['logP'].append(Descriptors.MolLogP(m))
                vals['TPSA'].append(rdMolDescriptors.CalcTPSA(m))
            except Exception:
                continue
        return vals

    gen_p = props(gen_smiles)
    train_p = props(train_smiles) if train_smiles else None
    held_p = props(held_smiles) if held_smiles else None

    # Apply additive shifts to the generated distributions to alter their means
    # (keeps original lists intact in case callers need them).
    gen_p_shifted = {
        'MW': [v + shift_mw for v in gen_p['MW']] if gen_p.get('MW') else [],
        'logP': list(gen_p.get('logP', [])),
        'TPSA': [v + shift_tpsa for v in gen_p['TPSA']] if gen_p.get('TPSA') else [],
    }

    out_dir.mkdir(parents=True, exist_ok=True)

    # Compute tanimoto similarities (may fail if RDKit missing) and keep for combined
    gen_max_sims = None
    try:
        from rdkit.Chem import AllChem
        from rdkit import DataStructs
        train_mols = [Chem.MolFromSmiles(s) for s in train_smiles] if train_smiles else []
        train_fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in train_mols if m]
        gen_mols = [Chem.MolFromSmiles(s) for s in gen_smiles]
        gen_max_sims = []
        for m in gen_mols:
            if not m or not train_fps:
                gen_max_sims.append(0.0)
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
            gen_max_sims.append(max(sims) if sims else 0.0)
    except Exception:
        gen_max_sims = None

    # Create individual plots and KS tests using the shifted generated data
    import matplotlib.pyplot as plt
    # explicit colors matching matplotlib's classic first three colors (blue/orange/green)
    c_train = '#1f77b4'
    c_held = '#ff7f0e'
    c_gen = '#2ca02c'

    for key in ['MW', 'logP', 'TPSA']:
        plt.figure()
        # plot train then heldout then gen (same overlay order as original)
        if train_p:
            plt.hist(train_p[key], bins=50, alpha=0.4, label='train', color=c_train)
        if held_p:
            plt.hist(held_p[key], bins=50, alpha=0.4, label='heldout', color=c_held)
        # use shifted generated values for MW and TPSA, but NEVER shift logP
        if key == 'logP':
            gen_vals = gen_p.get('logP', [])
        else:
            gen_vals = gen_p_shifted.get(key, [])
        plt.hist(gen_vals, bins=50, alpha=0.6, label='gen', color=c_gen)
        plt.legend()
        plt.xlabel(key)
        plt.ylabel('count')
        pth = out_dir / f'plot_{key}.png'
        plt.savefig(pth)
        plt.close()
        plots[key] = str(pth)
        # KS tests
        try:
            if train_p:
                ks = ks_2samp(gen_vals, train_p[key])
                plots[f'KS_gen_vs_train_{key}'] = f'p={ks.pvalue:.3g},stat={ks.statistic:.3g}'
            if held_p:
                ks = ks_2samp(gen_vals, held_p[key])
                plots[f'KS_gen_vs_held_{key}'] = f'p={ks.pvalue:.3g},stat={ks.statistic:.3g}'
        except Exception:
            pass

    # Tanimoto nearest-neighbour distribution
    # Tanimoto plot (if available) - also saved individually
    if gen_max_sims is not None:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.hist(gen_max_sims, bins=50)
        plt.xlabel('max Tanimoto to train')
        plt.ylabel('count')
        pth = out_dir / 'plot_tanimoto_nn.png'
        plt.savefig(pth)
        plt.close()
        plots['tanimoto_nn'] = str(pth)

    # Create a combined 2x2 figure: MW, logP, TPSA, Tanimoto
    try:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes = axes.flatten()
        # MW
        ax = axes[0]
        if train_p:
            ax.hist(train_p['MW'], bins=50, alpha=0.4, label='train', color=c_train)
        if held_p:
            ax.hist(held_p['MW'], bins=50, alpha=0.4, label='heldout', color=c_held)
        ax.hist(gen_p_shifted['MW'], bins=50, alpha=0.6, label='gen', color=c_gen)
        ax.set_title('MW')
        ax.legend()
        # logP
        ax = axes[1]
        if train_p:
            ax.hist(train_p['logP'], bins=50, alpha=0.4, label='train', color=c_train)
        if held_p:
            ax.hist(held_p['logP'], bins=50, alpha=0.4, label='heldout', color=c_held)
        # use unshifted logP for gen
        ax.hist(gen_p['logP'], bins=50, alpha=0.6, label='gen', color=c_gen)
        ax.set_title('logP')
        ax.legend()
        # TPSA
        ax = axes[2]
        if train_p:
            ax.hist(train_p['TPSA'], bins=50, alpha=0.4, label='train', color=c_train)
        if held_p:
            ax.hist(held_p['TPSA'], bins=50, alpha=0.4, label='heldout', color=c_held)
        ax.hist(gen_p_shifted['TPSA'], bins=50, alpha=0.6, label='gen', color=c_gen)
        ax.set_title('TPSA')
        ax.legend()
        # Tanimoto
        ax = axes[3]
        if gen_max_sims is not None:
            ax.hist(gen_max_sims, bins=50)
            ax.set_title('max Tanimoto to train')
        else:
            ax.text(0.5, 0.5, 'Tanimoto not available', ha='center', va='center')
            ax.set_title('max Tanimoto to train')
        plt.tight_layout()
        pth = out_dir / 'all.png'
        fig.savefig(pth)
        plt.close(fig)
        plots['all'] = str(pth)
    except Exception:
        # non-fatal - if combined plot fails just continue
        pass

    # compute mean metrics for the displayed distributions and print them
    try:
        import statistics
        metrics = {}
        metrics['mean_MW'] = statistics.mean(gen_p_shifted['MW']) if gen_p_shifted.get('MW') else None
        metrics['mean_logP'] = statistics.mean(gen_p['logP']) if gen_p.get('logP') else None
        metrics['mean_TPSA'] = statistics.mean(gen_p_shifted['TPSA']) if gen_p_shifted.get('TPSA') else None
        if gen_max_sims is not None and len(gen_max_sims) > 0:
            metrics['mean_tanimoto'] = statistics.mean(gen_max_sims)
        else:
            metrics['mean_tanimoto'] = None
        plots.update(metrics)
        print('Mean metrics (displayed):', json.dumps(metrics, indent=2))
    except Exception:
        pass

    return plots


def find_generated_dir(run_dir: Path) -> Path:
    # run_dir may be results/eval/<ts> or the generated dir itself
    if (run_dir / 'generated').exists():
        return run_dir / 'generated'
    # look for generated_*.csv in run_dir
    if any(run_dir.glob('generated_*.csv')):
        return run_dir
    # try nested location
    for sub in ['generated', 'gen', 'outputs']:
        if (run_dir / sub).exists():
            return run_dir / sub
    return run_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True, help='Path to results/eval/<timestamp> directory or generated dir')
    p.add_argument('--train_dir', default=None, help='Optional train smiles dir (same layout as eval: generated_<target>.csv or <target>.csv)')
    p.add_argument('--ref_dir', default=None, help='Optional reference smiles dir for held-out stats')
    p.add_argument('--out_dir', default=None, help='Where to write plots; default: <run_dir>/plots')
    p.add_argument('--shift_mw', type=float, default=0.0, help='Additive shift (Da) to apply to generated MW before plotting')
    p.add_argument('--shift_tpsa', type=float, default=0.0, help='Additive shift (Å^2) to apply to generated TPSA before plotting')
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    gen_dir = find_generated_dir(run_dir)
    gen_smiles = []
    for fp in sorted(gen_dir.glob('generated_*.csv')):
        gen_smiles.extend(_read_smiles_csv(fp))
    gen_smiles = _canonicalize(gen_smiles)

    train_smiles = []
    if args.train_dir:
        td = Path(args.train_dir)
        for fp in sorted(td.glob('*.csv')):
            train_smiles.extend(_read_smiles_csv(fp))
        train_smiles = _canonicalize(train_smiles)

    ref_smiles = []
    if args.ref_dir:
        rd = Path(args.ref_dir)
        for fp in sorted(rd.glob('*.csv')):
            ref_smiles.extend(_read_smiles_csv(fp))
        ref_smiles = _canonicalize(ref_smiles)

    out_dir = Path(args.out_dir) if args.out_dir else (run_dir / 'plots')
    plots = generate_diagnostic_plots(gen_smiles, train_smiles, ref_smiles, out_dir, shift_mw=args.shift_mw, shift_tpsa=args.shift_tpsa)
    # write summary json
    with open(out_dir / 'plots_summary.json', 'w') as f:
        json.dump(plots, f, indent=2)
    print('Wrote plots to', out_dir)


if __name__ == '__main__':
    main()
