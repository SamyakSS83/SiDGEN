import torch
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class ProteinHandler:
    """Handles ESM-2 embedding generation and caching for protein sequences."""
    
    def __init__(self, model_name: str = 'esm2_t33_650M_UR50D', device: str = 'cpu'):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._alphabet = None
        self._batch_converter = None
        self._cache = {}

    def _load_model(self):
        if self._model is None:
            try:
                import esm
                logger.info(f"Loading ESM model: {self.model_name}")
                self._model, self._alphabet = getattr(esm.pretrained, self.model_name)()
                self._model = self._model.eval().to(self.device)
                self._batch_converter = self._alphabet.get_batch_converter()
            except ImportError:
                raise ImportError("fair-esm is required for ProteinHandler. Install with `pip install fair-esm`.")

    @torch.no_grad()
    def get_embedding(self, sequence: str) -> torch.Tensor:
        """Generates ESM-2 embedding for a single sequence."""
        if sequence in self._cache:
            return self._cache[sequence]
            
        self._load_model()
        
        data = [("query", sequence)]
        _, _, tokens = self._batch_converter(data)
        tokens = tokens.to(self.device)
        
        out = self._model(tokens, repr_layers=[self._model.num_layers], return_contacts=False)
        rep = out["representations"][self._model.num_layers][0]  # [L+2, E]
        
        # Strip BOS and EOS
        rep = rep[1:len(sequence) + 1]
        
        # Add batch dimension and move to CPU to save GPU memory in cache
        embedding = rep.unsqueeze(0).cpu()
        self._cache[sequence] = embedding
        return embedding

    def clear_cache(self):
        self._cache.clear()
        
    def load_fasta_dir(self, fasta_dir: Path) -> Dict[str, str]:
        """Loads all sequences from a directory of FASTA files."""
        sequences = {}
        for fp in sorted(fasta_dir.glob("*.fasta")):
            with open(fp) as f:
                lines = [l.strip() for l in f if l.strip()]
            seq = ''.join([l for l in lines if not l.startswith('>')])
            sequences[fp.stem] = seq
        return sequences
