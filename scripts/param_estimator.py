"""Simple parameter-formula helper for SiDGen modules.

This script lists each major module, provides a human-readable formula
for its parameter count, and evaluates the formulas numerically using
reasonable defaults taken from `configs/masked_diffusion.yaml`.

It also exposes `estimate_for_stride(stride_len, seq_len=592, dtype='fp32')`
which returns parameter counts and pairwise-tensor memory estimates
for a given coarse `stride_len` (sequence length defaults to mean=592).

This is intentionally simple and conservative — it reports algebraic
formulas (as strings) and numeric evaluations. It does not attempt to
parse the model source dynamically; instead it mirrors the main
components in `sidgen/decoder_rope.py`, `sidgen/triangle.py`, and
`sidgen/model.py`.

Notes (post-TIB refactor):
- When folding + TIB-only conditioning is enabled, the model avoids allocating
    an $L\\times L$ pair grid; pair features are computed on the coarse grid
    of size $K=\\lceil L/\\text{stride}\\rceil$.
- Two learnable assignment projections (`_assign_tok`, `_assign_proto`) and a
    head-wise pair-bias projection (`_pair_bias_proj`) contribute extra params.
"""
from math import ceil
from typing import Dict, Tuple

# Defaults mirrored from configs/masked_diffusion.yaml and model defaults
DEFAULTS = dict(
    vocab_size=54,
    hidden_size=1280,        # decoder_hidd_dim
    seq_emb_dim=1280,        # seq_embedding_dim (ESM embedding dim)
    nhead=8,
    n_layers=4,
    expand_ff=3,             # expand_feedforward
    freq_emb_size=256,       # timestep embed frequency size (TimestepEmbedder)
    pair_dim=64,
    folding_heads=8,
    folding_head_dim=16,
    folding_transition_factor=3,
    use_folding=True,
    use_tib_conditioning=True,
)


def _fmt(n: int) -> str:
    """Human-friendly integer formatting."""
    for unit in ['','K','M','B']:
        if abs(n) < 1000 or unit == 'B':
            return f"{n:.0f}{unit}"
        n /= 1000.0


MODULE_FORMULAS = {
    # name: (formula_string, lambda(vars)->int)
    'EmbeddingLayer(vocab->hidden)': (
        'vocab_size * hidden_size',
        lambda v: v['vocab_size'] * v['hidden_size']
    ),
    'OutputLinear(hidden->vocab)': (
        'hidden_size * vocab_size + vocab_size (bias)',
        lambda v: v['hidden_size'] * v['vocab_size'] + v['vocab_size']
    ),
    'SeqLinear(seq_emb->hidden) (optional)': (
        'seq_emb_dim * hidden_size + hidden_size (bias)  # only if seq_emb_dim != hidden_size',
        lambda v: (v['seq_emb_dim'] * v['hidden_size'] + v['hidden_size']) if v['seq_emb_dim'] != v['hidden_size'] else 0
    ),
    'TimestepEmbedder MLP': (
        'freq_emb_size*hidden + hidden*hidden + 2*hidden (biases)',
        lambda v: v['freq_emb_size'] * v['hidden_size'] + v['hidden_size'] * v['hidden_size'] + 2 * v['hidden_size']
    ),
    'MultiHeadAttention (one MHA)': (
        '4*(d_model*d_model + d_model)  # w_q/w_k/w_v/w_out (each linear has weight+bias) + rotary_params',
        lambda v: 4 * (v['hidden_size'] * v['hidden_size'] + v['hidden_size']) + max(1, (v['hidden_size'] // v['nhead']) // 2)
    ),
    'DecoderLayer (one layer)': (
        '2*MHA + FFN + 3*(2*hidden) (LayerNorm params)',
        lambda v: (
            2 * (4 * (v['hidden_size'] * v['hidden_size'] + v['hidden_size']))  # two MHAs
            + (v['hidden_size'] * (v['hidden_size'] * v['expand_ff']) + (v['hidden_size'] * v['expand_ff'])  # ffn linear1
               + (v['hidden_size'] * v['hidden_size'] + v['hidden_size']))  # ffn linear2
            + 3 * (2 * v['hidden_size'])  # three LayerNorms with gamma+beta
        )
    ),
    'Decoder (all layers + embeddings)': (
        'vocab_embed + output_linear + optional seq_linear + sigma_map + n_layers * DecoderLayer + extra_proj (if pair_dim!=hidden)',
        None  # computed later
    ),
    'OuterLinear (single->pair)': (
        '(2*single_dim)*pair_dim + pair_dim (bias)',
        lambda v: (2 * v['hidden_size']) * v['pair_dim'] + v['pair_dim']
    ),
    'TIB Assignment Projections (2x Linear d->d, no bias)': (
        '2 * (hidden_size * hidden_size)  # _assign_tok + _assign_proto (bias=False)',
        lambda v: 2 * (v['hidden_size'] * v['hidden_size'])
    ),
    'PairBiasProj (pair->nhead)': (
        'pair_dim * nhead + nhead (bias)  # LayerNorm has elementwise_affine=False',
        lambda v: v['pair_dim'] * v['nhead'] + v['nhead']
    ),
    'FoldingBlock (approx)': (
        'attn_bias + single_attn + single_fc + outer_linear + triangle multiplications + pair_attns + pair_fc',
        None
    ),
}


def compute_decoder_total(v: Dict) -> int:
    """Compute decoder total parameter count from defaults/vars."""
    vocab = MODULE_FORMULAS['EmbeddingLayer(vocab->hidden)'][1](v)
    out_lin = MODULE_FORMULAS['OutputLinear(hidden->vocab)'][1](v)
    seq_lin = MODULE_FORMULAS['SeqLinear(seq_emb->hidden) (optional)'][1](v)
    sigma_map = MODULE_FORMULAS['TimestepEmbedder MLP'][1](v)

    # DecoderLayer per-layer estimate
    decoder_layer = MODULE_FORMULAS['DecoderLayer (one layer)'][1](v)
    layers_total = decoder_layer * v['n_layers']

    extra_proj = 0
    if v['pair_dim'] is not None and v['pair_dim'] != v['hidden_size']:
        extra_proj = v['pair_dim'] * v['hidden_size'] + v['hidden_size']

    total = vocab + out_lin + seq_lin + sigma_map + layers_total + extra_proj
    return total


def compute_foldingblock_approx(v: Dict) -> int:
    """Approximate FoldingBlock params by summing main components.

    This is conservative and intended to give a magnitude estimate rather than
    a mathematically exact count for every tiny LayerNorm flag.
    """
    # attn_bias linear: pair_dim * folding_heads + folding_heads (bias)
    attn_bias = v['pair_dim'] * v['folding_heads'] + v['folding_heads']

    # single_attn ~ 5 * single_dim * num_heads * head_dim + small biases
    single_attn = 5 * v['hidden_size'] * v['folding_heads'] * v['folding_head_dim'] + (v['folding_heads'] * v['folding_head_dim']) + v['hidden_size']

    # single_fc: linear up + linear down
    single_fc = v['hidden_size'] * (v['hidden_size'] * v['folding_transition_factor']) + (v['hidden_size'] * v['folding_transition_factor'])
    single_fc += (v['hidden_size'] * v['hidden_size'] * v['folding_transition_factor']) + v['hidden_size']

    # outer_linear
    outer = MODULE_FORMULAS['OuterLinear (single->pair)'][1](v)

    # triangle multiplications & pair attns: approximate as a few pair_dim^2 terms
    tri_mult = 2 * (v['pair_dim'] * (v['pair_dim'] * 2) + (v['pair_dim'] * (v['pair_dim'])) )
    pair_attns = 2 * (5 * v['pair_dim'] * v['folding_heads'] * v['folding_head_dim'] + v['pair_dim'])

    # pair fc
    pair_fc = v['pair_dim'] * (v['pair_dim'] * v['folding_transition_factor']) + (v['pair_dim'] * v['folding_transition_factor'])
    pair_fc += (v['pair_dim'] * v['pair_dim'] * v['folding_transition_factor']) + v['pair_dim']

    total = attn_bias + single_attn + single_fc + outer + tri_mult + pair_attns + pair_fc
    return int(total)


def estimate_for_stride(stride_len: int, seq_len: int = 592, dtype: str = 'fp32', *, use_folding: bool = True, use_tib_conditioning: bool = True) -> Dict:
    """Estimate params and pairwise memory impact for a given `stride_len`.

    Returns a dictionary with per-module param counts (numeric), total params,
    and pairwise tensor memory (bytes) for full resolution and strided (coarse) grid.
    """
    v = dict(DEFAULTS)
    v['use_folding'] = bool(use_folding)
    v['use_tib_conditioning'] = bool(use_tib_conditioning)
    L = int(seq_len)
    s = max(1, int(stride_len))
    Lc = ceil(L / s)

    # dtype element size
    if dtype == 'bf16' or dtype == 'bfloat16':
        dtype_bytes = 2
    elif dtype == 'fp16' or dtype == 'half':
        dtype_bytes = 2
    else:
        dtype_bytes = 4

    per_module = {}
    for name, (formula, fn) in MODULE_FORMULAS.items():
        if name.startswith('TIB') or name.startswith('PairBiasProj'):
            if not (v['use_folding'] and v['use_tib_conditioning']):
                continue
        if fn is None and name.startswith('Decoder'):
            val = compute_decoder_total(v)
        elif fn is None and name.startswith('FoldingBlock'):
            val = compute_foldingblock_approx(v) if v['use_folding'] else 0
        else:
            val = fn(v)
        per_module[name] = dict(formula=formula, params=int(val), params_human=_fmt(val))

    total_params = sum(m['params'] for m in per_module.values())

    # pair tensor element counts (approx): [L, L, pair_dim]
    pair_full_elems = L * L * v['pair_dim']
    pair_coarse_elems = Lc * Lc * v['pair_dim']
    pair_full_bytes = pair_full_elems * dtype_bytes
    pair_coarse_bytes = pair_coarse_elems * dtype_bytes

    # In the current model, full pair grids are only a conceptual baseline when TIB is enabled.
    alloc_full_pair = bool(v['use_folding'] and (not v['use_tib_conditioning']))
    alloc_coarse_pair = bool(v['use_folding'] and v['use_tib_conditioning'])

    return dict(
        seq_len=L,
        stride=s,
        seq_coarse= Lc,
        per_module=per_module,
        total_params=total_params,
        total_params_human=_fmt(total_params),
        pair_full_elems=pair_full_elems,
        pair_coarse_elems=pair_coarse_elems,
        pair_full_bytes=pair_full_bytes,
        pair_coarse_bytes=pair_coarse_bytes,
        alloc_full_pair=alloc_full_pair,
        alloc_coarse_pair=alloc_coarse_pair,
        dtype_bytes=dtype_bytes,
    )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Estimate SiDGen params and stride effects')
    parser.add_argument('--stride', type=int, default=4, help='coarse folding stride (default: 4)')
    parser.add_argument('--seq-len', type=int, default=592, help='sequence length (default: 592)')
    parser.add_argument('--dtype', type=str, default='bf16', choices=['bf16','fp32','fp16'], help='dtype for pairwise tensor memory estimate')
    parser.add_argument('--no-folding', action='store_true', help='exclude folding/TIB modules from estimate')
    parser.add_argument('--no-tib', action='store_true', help='assume folding uses full-sequence conditioning (allocates full pair grid)')
    args = parser.parse_args()

    out = estimate_for_stride(
        args.stride,
        seq_len=args.seq_len,
        dtype=args.dtype,
        use_folding=(not args.no_folding),
        use_tib_conditioning=(not args.no_tib),
    )

    print(f"Sequence length: {out['seq_len']}, stride: {out['stride']} -> coarse Lc={out['seq_coarse']}")
    print(f"Total params (approx): {out['total_params']} ({out['total_params_human']})")
    print('\nPer-module breakdown:')
    for k, v in out['per_module'].items():
        print(f"- {k}: {v['params']} params  | formula: {v['formula']}")

    print('\nPairwise tensor elements:')
    print(f"- full: {out['pair_full_elems']} elements ({out['pair_full_bytes']/1024**2:.2f} MiB @ {out['dtype_bytes']} bytes)")
    print(f"- coarse: {out['pair_coarse_elems']} elements ({out['pair_coarse_bytes']/1024**2:.2f} MiB @ {out['dtype_bytes']} bytes)")
    print(f"Allocated in model: full_pair={out['alloc_full_pair']} coarse_pair={out['alloc_coarse_pair']}")
    reduction = 100.0 * (1 - out['pair_coarse_bytes'] / out['pair_full_bytes']) if out['pair_full_bytes'] > 0 else 0.0
    print(f"Memory reduction from stride: {reduction:.1f}%")
