#!/usr/bin/env python
import argparse
import os
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging
from typing import List, Dict

from sidgen.model import ModelGenerator
from sidgen.evaluation.protein_handler import ProteinHandler
from sidgen.evaluation.core_metrics import get_all_metrics_report
from sidgen.evaluation.docking_handler import DockingHandler
from sidgen.evaluation.report_generator import ReportGenerator

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="SIDGen Evaluation Script")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--fasta_dir", type=str, help="Directory containing protein FASTA files")
    parser.add_argument("--fasta_file", type=str, help="Single FASTA file")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", help="Directory to save results")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of molecules to generate per protein")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for generation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    
    # Docking args
    parser.add_argument("--do_docking", action="store_true", help="Run docking evaluation")
    parser.add_argument("--vina_path", type=str, default="vina", help="Path to Vina executable")
    parser.add_argument("--receptor_pdbqt_dir", type=str, help="Directory containing prepared receptor PDBQT files")
    
    # Pocket definition (if doing docking)
    parser.add_argument("--pocket_center", type=float, nargs=3, help="Center of docking box (x y z)")
    parser.add_argument("--pocket_size", type=float, nargs=3, default=[20.0, 20.0, 20.0], help="Size of docking box (x y z)")

    return parser.parse_args()


def _read_fasta_file(fp: Path) -> str:
    """Read a FASTA file and return the concatenated sequence string."""
    lines: List[str] = []
    with open(fp, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('>'):
                continue
            lines.append(line)
    return "".join(lines)

def main():
    args = parse_args()
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Model
    logger.info(f"Loading model from {args.checkpoint}")
    model = ModelGenerator.load_from_checkpoint(args.checkpoint, load=True).to(args.device)
    model.eval()
    
    # 2. Setup Handlers
    protein_handler = ProteinHandler(device=args.device)
    report_gen = ReportGenerator(output_path)
    docking_handler = DockingHandler(vina_path=args.vina_path) if args.do_docking else None
    
    # 3. Load Sequences
    sequences = {}
    if args.fasta_dir:
        sequences = protein_handler.load_fasta_dir(Path(args.fasta_dir))
    elif args.fasta_file:
        fp = Path(args.fasta_file)
        sequences[fp.stem] = _read_fasta_file(fp)
    
    if not sequences:
        logger.error("No protein sequences found! Provide --fasta_dir or --fasta_file.")
        return

    all_results = []
    generated_rows = []

    # 4. Run Generation
    for name, seq in tqdm(sequences.items(), desc="Evaluating Proteins"):
        logger.info(f"Processing protein: {name}")
        
        try:
            # Get embedding [1, L, E]
            embedding = protein_handler.get_embedding(seq).to(args.device)

            # Generate molecules
            all_smiles = []
            num_batches = (args.num_samples + args.batch_size - 1) // args.batch_size
            
            for b in range(num_batches):
                remaining = args.num_samples - len(all_smiles)
                if remaining <= 0:
                    break
                cur_bs = min(args.batch_size, remaining)

                # Model expects a tuple: (protein_embeddings[B, L, E], protein_lengths[B])
                emb_batched = embedding.repeat(cur_bs, 1, 1)
                lengths = torch.full((cur_bs,), fill_value=embedding.shape[1], device=args.device, dtype=torch.int32)
                seq_cond = (emb_batched, lengths)

                res = model.generate_mols(seq_cond)
                # generate_mols returns (smiles_np, attention, mask)
                if isinstance(res, tuple):
                    smiles_np = res[0]
                else:
                    smiles_np = res
                if smiles_np is None:
                    continue
                all_smiles.extend([str(s) for s in list(smiles_np)])
            
            all_smiles = all_smiles[:args.num_samples]
            
            # 5. Calculate Metrics
            metrics = get_all_metrics_report(all_smiles)
            metrics["protein_name"] = name
            metrics["num_generated"] = int(len(all_smiles))
            
            # 6. Optional Docking
            if args.do_docking and args.receptor_pdbqt_dir:
                receptor_path = Path(args.receptor_pdbqt_dir) / f"{name}.pdbqt"
                if receptor_path.exists() and args.pocket_center:
                    logger.info(f"Docking for {name}...")
                    scores = []
                    for sm in tqdm(all_smiles, desc="Docking", leave=False):
                        score = docking_handler.run_docking_pipeline(
                            sm, str(receptor_path), args.pocket_center, args.pocket_size
                        )
                        if score is not None:
                            scores.append(score)
                    
                    if scores:
                        metrics["vina_min"] = float(min(scores))
                        metrics["vina_mean"] = float(np.mean(scores))
                else:
                    logger.warning(f"Receptor file not found for {name} or pocket center not provided.")

            all_results.append(metrics)
            
            # Collect for CSV
            for sm in all_smiles:
                generated_rows.append({"protein": name, "smiles": sm})

        except Exception as e:
            logger.error(f"Error processing {name}: {e}")

    # 7. Save Reports
    report_gen.save_metrics(all_results, prefix="batch_")
    report_gen.save_generated_samples(pd.DataFrame(generated_rows))
    report_gen.generate_summary_report(all_results)
    
    logger.info(f"Evaluation complete. Results saved in {args.output_dir}")

if __name__ == "__main__":
    main()
