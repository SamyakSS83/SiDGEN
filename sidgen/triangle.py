import math
from typing import Tuple

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange


class Linear(nn.Module):
    """Small Linear wrapper with simple init options to match repo style."""
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True, init: str = "default"):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=bias)
        if init == "glorot":
            nn.init.xavier_uniform_(self.lin.weight)
        elif init == "gating":
            nn.init.xavier_uniform_(self.lin.weight)
            if bias:
                nn.init.constant_(self.lin.bias, 0.0)
        elif init == "final":
            nn.init.xavier_uniform_(self.lin.weight)
        elif init == "normal":
            nn.init.normal_(self.lin.weight, std=0.02)
        elif init == "relu":
            nn.init.kaiming_normal_(self.lin.weight, nonlinearity="relu")

    def forward(self, x):
        return self.lin(x)


class Attention(nn.Module):
    def __init__(self, embed_dim: int, head_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.inf = 2.0 ** 15
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.q_proj = Linear(embed_dim, num_heads * head_dim, bias=False, init="glorot")
        self.k_proj = Linear(embed_dim, num_heads * head_dim, bias=False, init="glorot")
        self.v_proj = Linear(embed_dim, num_heads * head_dim, bias=False, init="glorot")
        self.gate_proj = Linear(embed_dim, num_heads * head_dim, init="gating")
        self.out_proj = Linear(num_heads * head_dim, embed_dim, init="final")

    def forward(self, x: torch.Tensor, mask: torch.Tensor, attn_bias: torch.Tensor = None) -> torch.Tensor:
        x = self.norm(x)
        query = einops.rearrange(self.q_proj(x), "... i (h c) -> ... h i c", h=self.num_heads, c=self.head_dim)
        key = einops.rearrange(self.k_proj(x), "... j (h c) -> ... h j c", h=self.num_heads, c=self.head_dim)
        value = einops.rearrange(self.v_proj(x), "... j (h c) -> ... h j c", h=self.num_heads, c=self.head_dim)
        gate = einops.rearrange(torch.sigmoid(self.gate_proj(x)), "... i (h c) -> ... h i c", h=self.num_heads, c=self.head_dim)
        logits = torch.einsum("...ic,...jc->...ij", self.scale * query, key)
        if attn_bias is not None:
            logits = logits + attn_bias
        attn_mask = einops.rearrange(mask, "... j -> ... 1 1 j")
        logits = logits.masked_fill(attn_mask < 0.5, -self.inf)
        attn = torch.softmax(logits, dim=-1)
        out = gate * torch.einsum("...ij,...jc -> ...ic", attn, value)
        out = einops.rearrange(out, "... h i c -> ... i (h c)")
        out = self.out_proj(out)
        return out


class TriangleAttention(nn.Module):
    def __init__(self, pair_dim: int, head_dim: int, num_heads: int, mode: str):
        super().__init__()
        if mode not in ("starting", "ending"):
            raise ValueError(f"Invalid mode: {mode}")
        self.attn = Attention(pair_dim, head_dim, num_heads)
        self.mode = mode

    def forward(self, pair: torch.Tensor, mask_2d: torch.Tensor) -> torch.Tensor:
        if self.mode == "ending":
            pair = einops.rearrange(pair, "... i j d -> ... j i d")
            mask_2d = einops.rearrange(mask_2d, "... i j -> ... j i")
        out = self.attn(pair, mask_2d)
        if self.mode == "ending":
            out = einops.rearrange(out, "... j i d -> ... i j d")
        return out


class TriangleMultiplication(nn.Module):
    def __init__(self, pair_dim: int, mode: str):
        super().__init__()
        if mode == "outgoing":
            self.equation = "...ikd,...jkd->...ijd"
        elif mode == "incoming":
            self.equation = "...kid,...kjd->...ijd"
        else:
            raise ValueError(f"Invalid mode: {mode}")
        self.norm = nn.LayerNorm(pair_dim, elementwise_affine=False)
        self.ab_proj = Linear(pair_dim, pair_dim * 2, init="default")
        self.ab_gate = Linear(pair_dim, pair_dim * 2, init="gating")
        self.ab_norm = nn.LayerNorm(pair_dim, elementwise_affine=False)
        self.out_proj = Linear(pair_dim, pair_dim, init="final")
        self.out_gate = Linear(pair_dim, pair_dim, init="gating")

    def forward(self, pair: torch.Tensor, mask_2d: torch.Tensor) -> torch.Tensor:
        pair = self.norm(pair)
        a, b = torch.chunk(
            mask_2d.unsqueeze(-1) * torch.sigmoid(self.ab_gate(pair)) * self.ab_proj(pair), 2, dim=-1
        )
        out = torch.sigmoid(self.out_gate(pair)) * self.out_proj(self.ab_norm(torch.einsum(self.equation, a, b)))
        return out


class OuterLinear(nn.Module):
    def __init__(self, single_dim: int, pair_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(single_dim, elementwise_affine=False)
        self.linear = Linear(single_dim * 2, pair_dim, init="final")
        self.chunk_threshold = 16
        self.chunk_size = 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        L = x.size(-2)
        if L <= self.chunk_threshold:
            x_i = einops.rearrange(x, "... i d -> ... i 1 d")
            x_j = einops.rearrange(x, "... j d -> ... 1 j d")
            out_in = torch.cat([x_i * x_j, x_i - x_j], dim=-1)
            return self.linear(out_in)
        
        # For large L, chunk both i and j to reduce peak memory
        chunks = []
        for start_i in range(0, L, self.chunk_size):
            end_i = min(L, start_i + self.chunk_size)
            x_i_slice = x[..., start_i:end_i, :]
            x_i = einops.rearrange(x_i_slice, "... i d -> ... i 1 d")
            
            j_chunks = []
            for start_j in range(0, L, self.chunk_size):
                end_j = min(L, start_j + self.chunk_size)
                x_j_slice = x[..., start_j:end_j, :]
                x_j = einops.rearrange(x_j_slice, "... j d -> ... 1 j d")
                
                # Compute pair features for this sub-chunk
                mul_feat = x_i * x_j  # [B, chunk_i, chunk_j, D]
                sub_feat = x_i - x_j  # [B, chunk_i, chunk_j, D]
                pair_feats = torch.cat([mul_feat, sub_feat], dim=-1)  # [B, chunk_i, chunk_j, 2*D]
                chunk_out = self.linear(pair_feats)
                j_chunks.append(chunk_out)
                del mul_feat, sub_feat, pair_feats, chunk_out
            
            # Concatenate j chunks
            i_chunk = torch.cat(j_chunks, dim=-2)  # [B, chunk_i, L, pair_dim]
            chunks.append(i_chunk)
            del x_i_slice, x_i, i_chunk, j_chunks
        
        return torch.cat(chunks, dim=-3)  # [B, L, L, pair_dim]


class FoldingBlock(nn.Module):
    def __init__(
        self,
        single_dim: int,
        pair_dim: int,
        head_dim: int,
        num_heads: int,
        transition_factor: int,
        pooling_mode: str = "strided",
    ):
        super().__init__()
        self.attn_bias = nn.Sequential(
            nn.LayerNorm(pair_dim, elementwise_affine=False),
            Linear(pair_dim, num_heads, init="normal"),
            Rearrange("... i j h -> ... h i j"),
        )
        self.single_attn = Attention(single_dim, head_dim, num_heads)
        self.single_fc = nn.Sequential(
            nn.LayerNorm(single_dim, elementwise_affine=False),
            Linear(single_dim, single_dim * transition_factor, init="relu"),
            nn.ReLU(),
            Linear(single_dim * transition_factor, single_dim, init="final"),
        )
        self.outer_linear = OuterLinear(single_dim, pair_dim)
        self.pair_mul_outgoing = TriangleMultiplication(pair_dim, "outgoing")
        self.pair_mul_incoming = TriangleMultiplication(pair_dim, "incoming")
        self.pair_attn_starting = TriangleAttention(pair_dim, head_dim, num_heads, "starting")
        self.pair_attn_ending = TriangleAttention(pair_dim, head_dim, num_heads, "ending")
        self.pair_fc = nn.Sequential(
            nn.LayerNorm(pair_dim, elementwise_affine=False),
            Linear(pair_dim, pair_dim * transition_factor, init="relu"),
            nn.ReLU(),
            Linear(pair_dim * transition_factor, pair_dim, init="final"),
        )
        # pooling_mode: 'strided' (default) preserves existing index-select downsample+
        # nearest upsample. 'diffpool' uses a differentiable soft-assignment (S) computed
        # from strided prototypes and performs S^T pair S pooling and reconstruction.
        if pooling_mode not in ("strided", "diffpool"):
            raise ValueError(f"Invalid pooling_mode: {pooling_mode}")
        self.pooling_mode = pooling_mode

    def forward(self, single: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor, coarse_stride: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Folding forward with optional coarse striding to reduce O(L^2) memory.

        If coarse_stride > 1, downsample single/pair by stride, run folding on the coarse grid,
        then interpolate pair back to full resolution. This approximates full attention while
        cutting memory roughly by stride^2.
        """
        if coarse_stride > 1:
            # Downsample indices
            idx = torch.arange(0, single.size(-2), coarse_stride, device=single.device)
            L = single.size(-2)
            Lc = idx.size(0)

            if self.pooling_mode == "strided":
                # Original behavior: simple index-select + nearest upsample
                single_coarse = single.index_select(-2, idx)
                mask_coarse = mask.index_select(-1, idx)
                # Pool pair to coarse grid (index-select)
                pair_coarse = pair.index_select(-3, idx).index_select(-2, idx)
                mask_2d = mask_coarse.unsqueeze(-1) * mask_coarse.unsqueeze(-2)
                single_coarse = single_coarse + self.single_attn(single_coarse, mask_coarse, attn_bias=self.attn_bias(pair_coarse))
                single_coarse = single_coarse + self.single_fc(single_coarse)
                pair_coarse = pair_coarse + self.outer_linear(single_coarse)
                pair_coarse = pair_coarse + self.pair_mul_outgoing(pair_coarse, mask_2d)
                pair_coarse = pair_coarse + self.pair_mul_incoming(pair_coarse, mask_2d)
                pair_coarse = pair_coarse + self.pair_attn_starting(pair_coarse, mask_2d)
                pair_coarse = pair_coarse + self.pair_attn_ending(pair_coarse, mask_2d)
                pair_coarse = pair_coarse + self.pair_fc(pair_coarse)
                # Interpolate back to full resolution using nearest-neighbor
                # Upsample single: [B, Lc, C] -> [B, L, C]
                single_coarse_NCL = single_coarse.transpose(1, 2)  # [B, C, Lc]
                single_up = F.interpolate(single_coarse_NCL, size=L, mode='nearest')  # [B, C, L]
                out_single = single_up.transpose(1, 2).contiguous()  # [B, L, C]

                # Upsample pair: [B, Lc, Lc, C] -> [B, C, L, L]
                pair_coarse_BCHW = pair_coarse.permute(0, 3, 1, 2).contiguous()  # [B, C, Lc, Lc]
                pair_up = F.interpolate(pair_coarse_BCHW, size=(L, L), mode='nearest')  # [B, C, L, L]
                out_pair = pair_up.permute(0, 2, 3, 1).contiguous()  # [B, L, L, C]
                return out_single, out_pair

            # DiffPool-style soft assignment pooling (learnable via prototypes derived from strided samples)
            # Compute prototypes by strided sampling (serves as initial cluster representatives)
            prototypes = single.index_select(-2, idx)  # [B, Lc, D]
            mask_coarse = mask.index_select(-1, idx)   # [B, Lc]

            # Compute assignment logits: similarity between each token and each prototype
            # logits shape: [B, L, Lc]
            d = float(single.size(-1))
            logits = torch.einsum('bid,bkd->bik', single, prototypes) / math.sqrt(d)
            # Mask out invalid tokens / prototypes
            if mask is not None:
                logits = logits.masked_fill(~mask.unsqueeze(-1).bool(), -1e9)
            if mask_coarse is not None:
                logits = logits.masked_fill(~mask_coarse.unsqueeze(1).bool(), -1e9)

            S = torch.softmax(logits, dim=-1)  # [B, L, Lc]

            # Pool single and pair via S^T X and S^T pair S
            single_coarse = torch.einsum('bik,bid->bkd', S, single)  # [B, Lc, D]
            pair_coarse = torch.einsum('bik,bijc,bjl->bklc', S, pair, S)  # [B, Lc, Lc, C]

            mask_2d = mask_coarse.unsqueeze(-1) * mask_coarse.unsqueeze(-2)

            # Run folding ops on coarse representation
            single_coarse = single_coarse + self.single_attn(single_coarse, mask_coarse, attn_bias=self.attn_bias(pair_coarse))
            single_coarse = single_coarse + self.single_fc(single_coarse)
            pair_coarse = pair_coarse + self.outer_linear(single_coarse)
            pair_coarse = pair_coarse + self.pair_mul_outgoing(pair_coarse, mask_2d)
            pair_coarse = pair_coarse + self.pair_mul_incoming(pair_coarse, mask_2d)
            pair_coarse = pair_coarse + self.pair_attn_starting(pair_coarse, mask_2d)
            pair_coarse = pair_coarse + self.pair_attn_ending(pair_coarse, mask_2d)
            pair_coarse = pair_coarse + self.pair_fc(pair_coarse)

            # Reconstruct to full resolution: pair_recon = S @ pair_coarse @ S^T, single_recon = S @ single_coarse
            out_single = torch.einsum('bik,bkd->bid', S, single_coarse)
            out_pair = torch.einsum('bik,bklc,bjl->bijc', S, pair_coarse, S)
            return out_single, out_pair
        else:
            mask_2d = mask.unsqueeze(-1) * mask.unsqueeze(-2)
            single = single + self.single_attn(single, mask, attn_bias=self.attn_bias(pair))
            single = single + self.single_fc(single)
            pair = pair + self.outer_linear(single)
            pair = pair + self.pair_mul_outgoing(pair, mask_2d)
            pair = pair + self.pair_mul_incoming(pair, mask_2d)
            pair = pair + self.pair_attn_starting(pair, mask_2d)
            pair = pair + self.pair_attn_ending(pair, mask_2d)
            pair = pair + self.pair_fc(pair)
            return single, pair
