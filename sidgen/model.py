from pathlib import Path
from typing import Tuple, Optional, Dict
import numpy as np
import torch
from torch import nn
import logging
import huggingface_hub

from .ligands.rdkit_utils import validate_smile, calc_chem_desc, tanimoto_smiles
from .ligands.smiles_tokenizer import ChemformerTokenizer
from .noise_schedule import _sample_t, q_xt, _sample_categorical, LogLinearNoise, PowerNoise, SigmoidWarpLogLinearNoise, GeometricNoise, Linear, CosineNoise, CosineSqrNoise
from .decoder_rope import Decoder_RoPE
from .triangle import FoldingBlock, OuterLinear

logger = logging.getLogger("sidgen")


class ModelGenerator(nn.Module):
    """
    SIDGen model with SMILES and ESM-2 protein encodings.
    """
    @staticmethod
    def get_exp_dir(
            exp_dir: str | None,
            output_dir: str,
            exp_dir_prefix: str,
            split: str
    ) -> Path:
        """Determines the experiment directory path."""
        if exp_dir:
            return Path(exp_dir)
        return Path(output_dir) / split / exp_dir_prefix

    def __init__(self, *args, **kwargs):
        """Initializes the nn.Module and configures the model."""
        super().__init__()
        self.hparams = kwargs # Store parameters manually for raw PyTorch loop

        self.data_dir = Path(kwargs["data_dir"])
        exp_dir = kwargs.get('exp_dir', None)
        self.exp_dir = self.get_exp_dir(
            exp_dir=exp_dir,
            output_dir=kwargs["output_dir"],
            exp_dir_prefix=kwargs["exp_dir_prefix"],
            split=kwargs["split"]
        )

        self.configure_model_params(**kwargs)

    @staticmethod
    def load_from_checkpoint(checkpoint_path, **kwargs):
        """Manually loads model from a checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        hparams = checkpoint.get("hyper_parameters", {})
        hparams.update(kwargs)
        hparams['load'] = True
        model = ModelGenerator(**hparams)
        state_dict = checkpoint.get("state_dict", checkpoint)
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v
        try:
            model.load_state_dict(new_state_dict)
        except RuntimeError:
            model.load_state_dict(state_dict)
        return model

    def configure_model_params(self, **kwargs):
        """Parses keyword arguments to configure the model, tokenizer, and training parameters."""

        self.learning_rate = kwargs.get('learning_rate', 1e-4)
        self.weight_decay = float(kwargs.get('weight_decay', 0.01))

        # Decoder params for masked diffusion
        decoder_params = {
            'nhead': kwargs.get('num_heads_decoder', 8),
            'n_layers': kwargs.get('num_decoder_layers', 4),
            'hidden_size': kwargs.get('decoder_hidd_dim', 1280),
            'expand_feedforward': kwargs.get('expand_feedforward', 3),
            'decoder_name': kwargs.get('decoder_name', 'decoder_re'),
        }
        # Tokenizer params
        tokenizer_path = kwargs.get('tokenizer_path')
        if tokenizer_path:
            self.tokenizer = ChemformerTokenizer(filename=tokenizer_path)
        else:
            default_tokenizer_name = kwargs.get('tokenizer_json_name', 'tokenizer_smiles_diffusion')
            self.tokenizer = ChemformerTokenizer(filename=str(self.data_dir / f"{default_tokenizer_name}.json"))

        # Masking params: selectable noise schedule
        noise_type = kwargs.get('noise_type', 'loglinear')
        if noise_type == 'loglinear':
            self.noise = LogLinearNoise(eps=kwargs.get('noise_eps', 1e-3))
        elif noise_type == 'power':
            self.noise = PowerNoise(gamma=kwargs.get('noise_gamma', 1.5), eps=kwargs.get('noise_eps', 1e-3))
        elif noise_type == 'sigmoidwarp':
            self.noise = SigmoidWarpLogLinearNoise(tau=kwargs.get('noise_tau', 0.25), center=kwargs.get('noise_center', 0.5), eps=kwargs.get('noise_eps', 1e-3))
        elif noise_type == 'cosine':
            self.noise = CosineNoise(eps=kwargs.get('noise_eps', 1e-3))
        elif noise_type == 'cosinesqr':
            self.noise = CosineSqrNoise(eps=kwargs.get('noise_eps', 1e-3))
        elif noise_type == 'geometric':
            self.noise = GeometricNoise(sigma_min=kwargs.get('noise_sigma_min', 1e-3), sigma_max=kwargs.get('noise_sigma_max', 1.0))
        elif noise_type == 'linear':
            self.noise = Linear(sigma_min=kwargs.get('noise_sigma_min', 0.0), sigma_max=kwargs.get('noise_sigma_max', 10.0))
        else:
            self.noise = LogLinearNoise(eps=kwargs.get('noise_eps', 1e-3))
        self.mask_index = self.tokenizer.mask_token_id

        # Sampler params
        self.max_length = int(kwargs.get('max_length', 1700))
        self.noise_removal = bool(kwargs.get('noise_removal', True))
        self.nucleus_p = float(kwargs.get('nucleus_p', 0.9))
        self.eta = float(kwargs.get('eta', 0.1))
        self.sampling_steps = int(kwargs.get('sampling_steps', 100))
        self.time_conditioning = False
        # Triangle interleave (Phase 2): 0 disables; >0 updates pair every k steps
        self.triangle_every_k = int(kwargs.get('triangle_every_k', 0))
        self.return_attention = bool(kwargs.get('return_attention', False))
        # Temperature schedule + CFG
        self.logit_temp_min = float(kwargs.get('logit_temp_min', 1.0))
        self.logit_temp_max = float(kwargs.get('logit_temp_max', 1.0))
        self.logit_temp_gamma = float(kwargs.get('logit_temp_gamma', 1.0))
        self.cfg_guidance_w = float(kwargs.get('cfg_guidance_w', 0.0))
        self.cfg_every_k = int(kwargs.get('cfg_every_k', 0))

        self.model = SidgenMaskedDiffusion(
            embedding_dim=kwargs.get('seq_embedding_dim', 1280),
            mask_index=self.mask_index,
            vocab_size=self.tokenizer.vocab_size,
            decoder_params=decoder_params,
            dropout=kwargs.get('dropout', 0.1),
            parametrization_strategy=kwargs.get('parametrization_strategy', 'subs'),
            use_folding=kwargs.get('use_folding', False),
            pair_dim=kwargs.get('pair_dim', 64),
            folding_heads=kwargs.get('folding_heads', 8),
            folding_head_dim=kwargs.get('folding_head_dim', 16),
            transition_factor=kwargs.get('folding_transition_factor', 3),
            folding_coarse_stride=kwargs.get('folding_coarse_stride', 1),
            folding_mode=kwargs.get('folding_mode', 'basic'),
            folding_cross_bias=kwargs.get('folding_cross_bias', False),
            pooling_mode=kwargs.get('pooling_mode', 'strided'),
            use_tib_conditioning=kwargs.get('use_tib_conditioning', True),
        )
        self.optimizer_type = kwargs.get('optimizer', 'AdamW')

    def generate_mols(self, sequence: Tuple[torch.Tensor, torch.Tensor],
                      return_attention=False) -> Tuple[np.array, torch.Tensor,np.array]:
        """Generates and validates SMILES strings for a given protein sequence.

        This method calls the internal sampler, decodes the generated tokens into
        SMILES strings, and filters out any invalid molecules.

        Args:
            sequence (Tuple[torch.Tensor, torch.Tensor]): The conditioned protein sequence
                embedding and its length.
            return_attention (bool): Whether to return attention maps from the sampler.

        Returns:
            Tuple[np.array, torch.Tensor, np.array]: A tuple containing the valid SMILES
            strings, corresponding attention maps, and the mask of valid indices.
        """
        samples, attention = self._sample(sequence, return_attention=return_attention)
        text_samples = self.tokenizer.decode(samples.long())
        text_samples = np.array([validate_smile(smile) for smile in text_samples])

        mask_invalid = (text_samples != None) & (text_samples != '.') & (text_samples != '')
        text_samples = text_samples[mask_invalid]
        if attention is not None:
            attention = attention[mask_invalid]

        return text_samples, attention, mask_invalid

    @property
    def device(self):
        return next(self.parameters()).device

    def common_step(self, batch, description, batch_idx, dataloader_idx=None, current_epoch=0, optimizer_step_idx: int | None = None):
        """Performs a common training, validation, or test step.

            This method takes a batch, applies noise according to the diffusion
            timestep, runs the model forward, calculates the loss, and returns metrics.

            Args:
                batch (Tuple): The input batch from the dataloader.
                description (str): The step description (e.g., 'train', 'val').
                batch_idx (int): The index of the batch.
                current_epoch (int): Standard epoch counter.

            Returns:
                Tuple[torch.Tensor, Dict]: The calculated loss and metrics.
         """
        sequence, smiles, seq_id, smi_id = batch

        # Get data and apply noise
        X, length = smiles
        bs = X.shape[0]
        X = X.squeeze(-1)
        padding_mask = (X != 0).float()  # 0 is pad token id
        t = _sample_t(X.shape[0], X.device)
        # Curriculum masking: scale t to a lower maximum early in training
        if description == 'train' and self.hparams.get('use_curriculum', False):
            ramp_epochs = max(1, self.hparams.get('curriculum_epochs', 30))
            curriculum_scale = min(1.0, (current_epoch + 1) / ramp_epochs)
            # shrink high-noise region: map t -> curriculum_scale * t
            t = torch.clamp(t * curriculum_scale, 1e-3, 1.0)
        sigma, dsigma = self.noise(t)
        move_chance = 1 - torch.exp(-sigma[:, None])
        xt = q_xt(X, move_chance, self.mask_index)
        xt = xt.unsqueeze(dim=2)
        smiles_t = (xt, length, None)

        pred_x, _ = self.model(sequence, smiles_t, sigma, padding_mask)
        total_loss = self.loss_mdlm(X.long(), pred_x, sigma, dsigma, padding_mask=None)

        # Optional legacy invalid penalty (argmax-based; kept for backward compatibility)
        if description == 'train' and self.hparams.get('invalid_penalty', 0.0) > 0 and batch_idx % 50 == 0:
            with torch.no_grad():
                tokens_max = pred_x.argmax(dim=-1)
                sample_decoded = self.tokenizer.decode(tokens_max[: min(16, len(tokens_max))].long())
                valid_flags = [validate_smile(sm) not in (None, '.', '') for sm in sample_decoded]
                frac_invalid = 1.0 - (sum(valid_flags) / max(1, len(valid_flags)))
            total_loss = total_loss + self.hparams['invalid_penalty'] * frac_invalid

        # RDKit sample evaluation (validity + tanimoto)
        eval_every = self.hparams.get('sample_eval_every', 50)
        run_eval = False
        if description == 'train':
            run_eval = (batch_idx % max(1, eval_every) == 0)
        else:
            run_eval = True
            
        metrics = {}
        if run_eval:
            tokens = pred_x.argmax(dim=-1) * padding_mask
            true_smiles = self.tokenizer.decode(X.long())
            # decode a small subset for speed
            n_eval = min(self.hparams.get('sample_eval_n', 8), len(tokens))
            pred_smiles = [smile for smile in self.tokenizer.decode(tokens[:n_eval])]
            pred_smiles_valid = [validate_smile(smile) for smile in pred_smiles]

            try:
                tanimoto = np.asarray([tanimoto_smiles(mol_pred, mol_ref) for mol_pred, mol_ref
                                       in zip(pred_smiles_valid, true_smiles[:n_eval]) if mol_pred is not None])
                tanimoto_mean = np.mean(tanimoto) if len(tanimoto) > 0 else 0
                num_mols_valid = len(tanimoto)
            except Exception:
                num_mols_valid = 0
                tanimoto_mean = 0.0
            
            metrics[f"{description}_tanimoto"] = tanimoto_mean
            metrics[f"{description}_perc_of_valid"] = num_mols_valid / n_eval * 100

        # In-loop validity regularization.
        # The RDKit validity indicator is non-differentiable, so we use a minimal score-function
        # (REINFORCE) estimator: encourage higher log-probability for sampled sequences that are valid.
        if description == 'train':
            lam_valid = float(self.hparams.get('validity_penalty_weight', 0.0) or 0.0)
            every = int(self.hparams.get('validity_penalty_every', 0) or 0)
            n_samples = int(self.hparams.get('validity_penalty_n', 0) or 0)
            if lam_valid > 0.0 and every > 0 and n_samples > 0 and optimizer_step_idx is not None and (optimizer_step_idx % every == 0):
                n_rl = min(int(n_samples), int(pred_x.shape[0]))
                if n_rl > 0:
                    logp = pred_x[:n_rl]  # [B, L, V] (already normalized log-probabilities under SUBS)
                    pad = padding_mask[:n_rl] if padding_mask is not None else None
                    # Sample tokens from the model distribution (sampling itself is not differentiated).
                    with torch.no_grad():
                        sampled_tokens = torch.distributions.Categorical(logits=logp).sample()  # [B, L]
                        if pad is not None:
                            sampled_tokens = sampled_tokens.masked_fill(pad < 0.5, 0)
                        sampled_smiles = self.tokenizer.decode(sampled_tokens.long())
                        valid_flags = [validate_smile(sm) not in (None, '.', '') for sm in sampled_smiles]
                        valid = torch.tensor(valid_flags, device=logp.device, dtype=torch.float32)

                    # Sequence log-prob under current model: sum over positions (masked by padding).
                    tok_logp = torch.gather(logp, dim=-1, index=sampled_tokens.unsqueeze(-1)).squeeze(-1)  # [B, L]
                    if pad is not None:
                        tok_logp = tok_logp * pad
                    seq_logp = tok_logp.sum(dim=-1)  # [B]

                    # Baseline reduces variance; detach so it does not introduce extra gradients.
                    baseline = valid.mean().detach()
                    # We want to maximize validity => maximize E[valid]; minimize negative.
                    # Loss = - (valid - baseline) * log p(x)
                    rl_loss = -lam_valid * ((valid - baseline) * seq_logp).mean()
                    total_loss = total_loss + rl_loss

                    frac_invalid = float((1.0 - valid.mean()).item())
                    metrics[f"{description}_validity_penalty_frac_invalid"] = frac_invalid * 100.0
                    metrics[f"{description}_validity_penalty"] = float(rl_loss.detach().item())

        metrics[f"{description}_loss"] = total_loss.item()
        return total_loss, metrics

    def get_optimizer(self):
        """Standard PyTorch optimizer initialization."""
        if self.weight_decay > 0.:
            optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        else:
            if self.optimizer_type == 'AdamW':
                optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=0.0)
            else:
                optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer

    def loss_mdlm(self, x_0, model_output, sigma, dsigma, padding_mask=None):
        """Loss for SUBS parameterization, continuous time case"""
        log_p_theta = torch.gather(
            input=model_output,
            dim=-1,
            index=x_0[:, :, None]).squeeze(-1)

        loss = - log_p_theta * (dsigma / torch.expm1(sigma))[:, None]

        if padding_mask is not None:
            return (loss * padding_mask).sum() / padding_mask.sum()
        return loss.mean()
    
    def _sample_prior(self, *batch_dims):
        return self.mask_index * torch.ones(*batch_dims, dtype=torch.int64)

    def _ddpm_caching_update(self, sequence, x, t, dt, p_x0=None, conf=None,
                             return_attention=False):
        attention = None
        if t.ndim > 1:
            t = t.squeeze(-1)
        sigma_t, _ = self.noise(t)
        assert t.ndim == 1
        move_chance_t = t[:, None, None]
        move_chance_s = (t - dt)[:, None, None]
        assert move_chance_t.ndim == 3, move_chance_t.shape
        padding_mask = (x != 0).float()
        
        if p_x0 is None:
            # conditional log-probabilities
            p_x0_log, attention = self.model(
                sequence,
                (x.unsqueeze(dim=2), None, None),
                sigma_t,
                padding_mask,
                return_attention=return_attention,
                extra_condition_override=getattr(self, '_cached_extra_condition', None),
                cross_key_bias_seq_override=getattr(self, '_cached_cross_key_bias_seq', None)
            )
            # Optional classifier-free guidance (log-space)
            if getattr(self, 'cfg_guidance_w', 0.0) > 0:
                need_refresh = True
                if getattr(self, '_cfg_cache_step', None) is not None and getattr(self, 'cfg_every_k', 0) > 0:
                    # refresh only every k calls
                    need_refresh = (self._cfg_cache_step % self.cfg_every_k) == 0
                if not hasattr(self, '_p_uncond_log_cache') or need_refresh:
                    zeros_seq = (torch.zeros_like(sequence[0]), torch.zeros_like(sequence[1]))
                    p_uncond_log, _ = self.model(
                        zeros_seq,
                        (x.unsqueeze(dim=2), None, None),
                        sigma_t,
                        padding_mask,
                        return_attention=False,
                        extra_condition_override=None,
                        cross_key_bias_seq_override=None
                    )
                    self._p_uncond_log_cache = p_uncond_log.detach()
                self._cfg_cache_step = 1 if getattr(self, '_cfg_cache_step', None) is None else (self._cfg_cache_step + 1)
                w = self.cfg_guidance_w
                p_x0_log = p_x0_log + w * (p_x0_log - self._p_uncond_log_cache)

            # Temperature schedule: T(t) = Tmin + (Tmax - Tmin) * t^gamma
            T = self.logit_temp_min + (self.logit_temp_max - self.logit_temp_min) * torch.pow(t.unsqueeze(-1), self.logit_temp_gamma)
            # broadcast T to [B, L, 1]
            while T.ndim < p_x0_log.ndim:
                T = T.unsqueeze(-1)
            p_x0 = torch.softmax(p_x0_log / (T + 1e-6), dim=-1)
            if self.nucleus_p < 1:
                sorted_probs, sorted_indices = torch.sort(p_x0, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                top_p_mask = cumulative_probs <= self.nucleus_p
                top_p_mask[..., 0] = True
                nucleus_probs = sorted_probs * top_p_mask
                nucleus_probs /= nucleus_probs.sum(dim=-1, keepdim=True)
                p_x0 = torch.zeros_like(p_x0).scatter_(-1, sorted_indices, nucleus_probs)
        
        assert move_chance_t.ndim == p_x0.ndim
        
        # Use remdm-cap sampler
        alpha_t = (1 - move_chance_t)[0].item()
        alpha_s = (1 - move_chance_s)[0].item()
        if alpha_t > 0:
            sigma = min(self.eta, (1 - alpha_s) / alpha_t)
        else:
            sigma = self.eta
        q_xs = p_x0 * (1 - sigma)
        q_xs[..., self.mask_index] = sigma
        q_xs_2 = p_x0 * ((alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t))
        q_xs_2[..., self.mask_index] = (1 - alpha_s - sigma * alpha_t) / (1 - alpha_t)
        copy_flag = (x != self.mask_index).to(torch.bool)
        q_xs = torch.where(copy_flag.unsqueeze(-1), q_xs, q_xs_2)
        xs = _sample_categorical(q_xs)

        if torch.allclose(xs, x) and not self.time_conditioning:
            p_x0_cache = p_x0
        else:
            p_x0_cache = None

        return p_x0_cache, xs, conf, attention

    @torch.no_grad()
    def _sample(self, sequence, eps=1e-3, return_attention=False):
        """Generate samples from the model"""
        num_steps = self.sampling_steps
        bs = sequence[0].shape[0]
        x = self._sample_prior(bs, self.max_length).to(self.device)

        timesteps = torch.linspace(1, eps, num_steps + 1, device=self.device)
        dt = (1 - eps) / num_steps
        p_x0_cache = None

        min_t = timesteps[-1].item()
        confident_score = - torch.ones_like(x, device=self.device) * torch.inf
        # Initialize cached structural conditioning for interleaving (Phase 2)
        self._cached_extra_condition = None
        self._cached_cross_key_bias_seq = None
        if getattr(self, 'triangle_every_k', 0) > 0 and getattr(self, 'model', None) is not None:
            if getattr(self.model, 'use_folding', False):
                extra_cond, bias_seq = self.model.get_conditioning(sequence[0])
                self._cached_extra_condition = extra_cond
                self._cached_cross_key_bias_seq = bias_seq
        
        for i in range(num_steps):
            t = timesteps[i] * torch.ones(bs, 1, device=self.device)
            p_x0_cache, x_next, confident_score, attention = self._ddpm_caching_update(
                sequence, x, t, dt, p_x0=p_x0_cache, conf=confident_score,
                return_attention=return_attention)

            if (not torch.allclose(x_next, x)):
                p_x0_cache = None
            x = x_next
            # Refresh conditioning every k steps
            if getattr(self, 'triangle_every_k', 0) > 0 and ((i + 1) % self.triangle_every_k == 0):
                if getattr(self.model, 'use_folding', False):
                    extra_cond, bias_seq = self.model.get_conditioning(sequence[0])
                    self._cached_extra_condition = extra_cond
                    self._cached_cross_key_bias_seq = bias_seq

        if self.noise_removal: 
            t = min_t * torch.ones(bs, 1, device=self.device)
            unet_conditioning = self.noise(t)[0]
            padding_mask = (x != 0).float()
            x, attention = self.model(
                sequence,
                (x, None, None),
                unet_conditioning.squeeze(-1),
                padding_mask,
                return_attention=return_attention,
                extra_condition_override=getattr(self, '_cached_extra_condition', None),
                cross_key_bias_seq_override=getattr(self, '_cached_cross_key_bias_seq', None)
            )
            x = x.argmax(dim=-1)

        # Lightweight rejection-resample (single pass) to improve validity (optional)
        if getattr(self.hparams, 'invalid_penalty', 0.0) > 0:
            decoded = self.tokenizer.decode(x.long())
            invalid_mask = torch.tensor([validate_smile(sm) in (None, '.', '') for sm in decoded], device=self.device)
            if invalid_mask.any():
                # Re-mask invalid sequences and run one more clean denoising step
                x[invalid_mask] = self.mask_index
                t = min_t * torch.ones(int(invalid_mask.sum()), 1, device=self.device)
                unet_conditioning = self.noise(t)[0]
                sub_seq = (sequence[0][invalid_mask], sequence[1][invalid_mask])
                pad_mask = (x[invalid_mask] != 0).float()
                refined_logits, _ = self.model(
                    sub_seq,
                    (x[invalid_mask], None, None),
                    unet_conditioning.squeeze(-1),
                    pad_mask,
                    extra_condition_override=getattr(self, '_cached_extra_condition', None),
                    cross_key_bias_seq_override=getattr(self, '_cached_cross_key_bias_seq', None)
                )
                x[invalid_mask] = refined_logits.argmax(dim=-1)
        return x, attention


class SidgenMaskedDiffusion(nn.Module, huggingface_hub.PyTorchModelHubMixin):
    """The core Protobind-Diff model, which uses a Transformer decoder with RoPE.

    This model is designed for a masked diffusion task and supports conditioning
    on ESM-2 protein embeddings and generating ligands with a ChemformerTokenizer.
    """


    def __init__(self,
                 embedding_dim: int,
                 mask_index: int,
                 vocab_size: int,
                 decoder_params: Optional[dict] = None,
                 dropout: float = 0.2,
                 parametrization_strategy: str = 'subs',
                 use_folding: bool = False,
                 pair_dim: int = 64,
                 folding_heads: int = 8,
                 folding_head_dim: int = 16,
                 transition_factor: int = 3,
                 folding_coarse_stride: int = 1,
                 folding_mode: str = 'basic',
                 folding_cross_bias: bool = False,
                 pooling_mode: str = 'strided',
                 use_tib_conditioning: bool = True,
                 **kwargs) -> None:
        """Initializes the SidgenMaskedDiffusion model.

        Args:
            embedding_dim (int): The dimension of the protein sequence embeddings.
            mask_index (int): The token ID for the MASK token.
            vocab_size (int): The size of the ligand's vocabulary.
            decoder_params (Optional[dict]): A dictionary of parameters for the
                internal Transformer decoder (e.g., nhead, n_layers).
            dropout (float): The dropout rate.
            parametrization_strategy (str): The diffusion parameterization to use.
                Currently only 'subs' is supported.
        """
        super().__init__()

        self.neg_infinity = -1000000.0
        self.parametrization_strategy = parametrization_strategy
        self.decoder_name = decoder_params.pop('decoder_name')
        expand_feedforward = decoder_params.pop('expand_feedforward')
        self.mask_index = mask_index

        # Optional folding / triangle prototype
        self.use_folding = use_folding
        self.use_tib_conditioning = bool(use_tib_conditioning)
        if self.use_folding:
            # OuterLinear used on the *bottleneck* (K tokens), avoiding LxL allocations.
            self.outer_linear_pair = OuterLinear(embedding_dim, pair_dim)
            # Folding block runs on the coarse grid only.
            self.folding_block = FoldingBlock(embedding_dim, pair_dim, folding_head_dim, folding_heads, transition_factor, pooling_mode=pooling_mode)
            self.folding_coarse_stride = folding_coarse_stride
            # Folding behavior controls
            self.folding_mode = folding_mode
            self.folding_cross_bias = folding_cross_bias
            # Learnable projections for soft assignment (DiffPool-like)
            self._assign_tok = nn.Linear(embedding_dim, embedding_dim, bias=False)
            self._assign_proto = nn.Linear(embedding_dim, embedding_dim, bias=False)
            # Pre-initialize projector to avoid lazy init issues with torch.compile
            n_heads = decoder_params.get('nhead', 8)
            self._pair_bias_proj = nn.Sequential(
                nn.LayerNorm(pair_dim, elementwise_affine=False),
                nn.Linear(pair_dim, n_heads)
            )

        # Decoder options
        if self.decoder_name == 'decoder_re':
            self.decoder = Decoder_RoPE(vocab_size, embedding_dim, expand_feedforward=expand_feedforward,
                                        dropout=dropout, pair_dim=pair_dim, **decoder_params)
        else:
            raise ValueError(f"Model only supports decoder with rotary embeddings ('decoder_re'), got: {self.decoder_name}")

    def forward(self,
                sequence: Tuple[torch.Tensor, torch.Tensor],
                ligands: Tuple[torch.Tensor, torch.Tensor],
                sigma: torch.Tensor,
                mask_ligand: torch.Tensor,
                return_attention: bool = False,
                extra_condition_override: Optional[torch.Tensor] = None,
                cross_key_bias_seq_override: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Performs the main forward pass of the diffusion model.

        Args:
            sequence (Tuple[torch.Tensor, torch.Tensor]): A tuple of the conditioning
                protein sequence embeddings and their lengths.
            ligands (Tuple[torch.Tensor, torch.Tensor]): A tuple
                containing the noised ligand `xt`and its length.
            sigma (torch.Tensor): The diffusion timestep (noise level).
            mask_ligand (torch.Tensor): The padding mask for the ligand.
            return_attention (bool): If True, returns attention weights from the decoder.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the final predicted logits
            and the attention weights.
        """

        sequence, sequence_lengths = sequence
        xt, ligand_lengths, _ = ligands

        # Optionally compute folding-aware pair representation and project
        #  (a) pooled per-residue vectors for extra_condition
        #  (b) cross-attention key bias per head for sequence keys
        extra_condition = None
        cross_key_bias_seq = None
        if self.use_folding:
            if (extra_condition_override is not None) or (cross_key_bias_seq_override is not None):
                extra_condition = extra_condition_override
                cross_key_bias_seq = cross_key_bias_seq_override
            else:
                extra_condition, cross_key_bias_seq = self.get_conditioning(sequence)

        # Decode ligand
        ligand_masked = xt.squeeze(-1).long()
        # If using TIB-only conditioning, route cross-attention through the bottleneck tokens only.
        seq_for_decoder = None if (self.use_folding and self.use_tib_conditioning) else sequence
        len_for_decoder = None if (self.use_folding and self.use_tib_conditioning) else sequence_lengths

        ligand_decoded, attention = self.decoder(
            ligand_masked,
            sigma,
            seq_for_decoder,
            len_for_decoder,
            lig_padding_mask=None,
            extra_condition=extra_condition,
            cross_key_bias_seq=cross_key_bias_seq,
            return_attention=return_attention,
        )

        # Apply parametrization
        ligand_decoded = self.parametrization(ligand_decoded, xt)

        return ligand_decoded, attention

    def parametrization(self, logits, xt):
        """Applies the chosen parameterization to the model's output logits.

        The 'subs' strategy modifies the logits to represent the probability
        p(x_{t-1}|x_t), enforcing that unmasked tokens remain unchanged.

        Args:
            logits (torch.Tensor): The raw output logits from the decoder.
            xt (torch.Tensor): The noised input ligand at timestep t.

        Returns:
            torch.Tensor: The re-parameterized logits.
        """
        if self.parametrization_strategy == 'subs':
            # 1. Mask the MASK token index functionally
            mask_indices = torch.tensor([self.mask_index], device=logits.device)
            # Use dtype-appropriate negative infinity to avoid overflow in float16
            neg_inf = torch.finfo(logits.dtype).min
            mask_token_mask = torch.zeros(logits.shape[-1], device=logits.device, dtype=logits.dtype).index_fill(0, mask_indices, neg_inf)
            logits = logits + mask_token_mask

            # 2. Normalize
            logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)

            # 3. Handle unmasked tokens functionally
            xt_flat = xt.squeeze(-1)
            unmasked_mask = (xt_flat != self.mask_index).unsqueeze(-1) # [B, L, 1]

            # one_hot for target values: 0 at xt, -inf elsewhere
            one_hot = torch.nn.functional.one_hot(xt_flat.long(), num_classes=logits.shape[-1]).to(logits.dtype)
            logits_unmasked = (1.0 - one_hot) * neg_inf

            # Combine without in-place mutation
            logits = torch.where(unmasked_mask, logits_unmasked, logits)
        else:
            raise NotImplementedError(f'Parametrization strategy {self.parametrization_strategy} not implemented')
        return logits

    def get_conditioning(self, sequence: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute folding-based conditioning tensors from the protein sequence.

        Returns a tuple of (extra_condition, cross_key_bias_seq) to be used in the decoder.
        """
        if not self.use_folding:
            return None, None

        # Mask (float) for padded residues
        mask = (sequence.sum(dim=-1) != 0).to(dtype=sequence.dtype)

        # Build K = ceil(L / s) prototypes by striding, then learn soft assignment S (DiffPool-like).
        s = int(getattr(self, 'folding_coarse_stride', 1))
        if s < 1:
            s = 1
        if s == 1:
            # Degenerate bottleneck: K=L
            z = sequence
            mask_coarse = mask
        else:
            idx = torch.arange(0, sequence.size(1), s, device=sequence.device)
            prototypes = sequence.index_select(1, idx)  # [B, K, D]
            mask_coarse = mask.index_select(1, idx)     # [B, K]
            tok = self._assign_tok(sequence)
            proto = self._assign_proto(prototypes)
            d = float(sequence.size(-1))
            logits = torch.einsum('bid,bkd->bik', tok, proto) / (d ** 0.5)  # [B, L, K]
            # Mask invalid tokens / prototypes
            neg_inf = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(mask.unsqueeze(-1) < 0.5, neg_inf)
            logits = logits.masked_fill(mask_coarse.unsqueeze(1) < 0.5, neg_inf)
            S = torch.softmax(logits, dim=-1)  # [B, L, K]
            # Pool residue embeddings into bottleneck tokens
            z = torch.einsum('bik,bid->bkd', S, sequence)  # [B, K, D]

        # Compute pair features on the coarse grid only (avoids LxL allocations)
        pair = self.outer_linear_pair(z)  # [B, K, K, pair_dim]
        z_out, pair_out = self.folding_block(z, pair, mask_coarse, coarse_stride=1)

        # Conditioning tokens for the decoder: use the bottleneck single features (z_out)
        extra_condition = z_out

        # Optional cross-attention bias per head computed from coarse pair features
        cross_key_bias_seq = None
        if getattr(self, 'folding_mode', 'basic') == 'full' or getattr(self, 'folding_cross_bias', False):
            bias_logits = self._pair_bias_proj(pair_out.mean(dim=-2))  # [B, K, H]
            cross_key_bias_seq = bias_logits.transpose(1, 2).contiguous()  # [B, H, K]
        return extra_condition, cross_key_bias_seq