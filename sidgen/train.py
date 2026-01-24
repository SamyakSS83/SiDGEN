#!/usr/bin/env python3

"""
Training script for SidgenMaskedDiffusion model.

Example usage:
python train.py -o ./experiment_dir --exp_dir_prefix experiment_name --yaml ./configs/masked_diffusion.yaml
"""
import json
import logging
import warnings
from pathlib import Path
import numpy as np
import torch
import os

import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
try:
    from torch.amp import autocast, GradScaler
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm

from sidgen.parsers import argparse_config_train
from sidgen.model import ModelGenerator
from sidgen.data_loader import ProtobindDataModule, SplittingMethod


warnings.filterwarnings("ignore", message="Trying to infer the `batch_size` from an ambiguous collection.",
                        category=UserWarning)
logger = logging.getLogger("sidgen")


def setup_dataloader(*args, **kwargs):
    """Initializes and prepares the ProtobindDataModule.

        This function handles creating the data splits on disk (if necessary)
        and setting up the dataset for use by the Trainer.

        Args:
            **kwargs: A dictionary of arguments, typically from argparse.

        Returns:
            ProtobindDataModule: The fully set up data module.
    """

    data_dir = Path(kwargs["data_dir"])
    exp_dir = kwargs.get('exp_dir', None)
    exp_dir = ModelGenerator.get_exp_dir(
        exp_dir=exp_dir, output_dir=kwargs["output_dir"],
        exp_dir_prefix=kwargs["exp_dir_prefix"], split=kwargs["split"]
    )
    sm_dict = {sm.name: sm for sm in SplittingMethod}

    # dataset params for masked diffusion
    dataset_params = {
        'randomize': kwargs.get('randomize_smiles', False),
        'sample_smiles': kwargs.get('sample_smiles', False),
        'tokenizer_json_name': kwargs['tokenizer_json_name']
    }

    data_module = ProtobindDataModule(
        data_dir=data_dir,
        exp_dir=exp_dir,
        splitting_method=sm_dict[kwargs["split"]],
        batch_volume=kwargs["batch_volume"],
        num_workers=kwargs["num_workers"],
        sequence_type=kwargs.get('sequence_type', 'esm_zip'),
        esm_model_name=kwargs.get('esm_model_name', 'esm2_t33_650M_UR50D'),
        max_size_batch=kwargs['max_size_batch'],
        dataset_params=dataset_params,
        float_type=kwargs['float'],
    )

    logger.info(f"Experiment will run in {exp_dir.absolute().resolve()}.")

    # Note: prepare_data will create file only if it does not exist
    if not kwargs['load']:
        data_module.prepare_data(
            cutoff=kwargs["splitting_cutoff"],
            seed=kwargs['seed'],
            split_target_key=kwargs.get("split_target_key", "sequence"),
            valid_fraction=kwargs['valid_fraction'],
            test_fraction=kwargs['test_fraction'],
        )
    data_module.setup()
    return data_module

def train_manual(rank, world_size, args, data_module, model):
    """Manual PyTorch training loop with DDP or DataParallel support."""
    distributed = world_size > 1
    use_data_parallel = getattr(args, 'use_data_parallel', False)
    
    if distributed:
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12355'
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        device_id = args.gpu_list[rank] if hasattr(args, 'gpu_list') else rank
        torch.cuda.set_device(device_id)
        device = torch.device(f"cuda:{device_id}")
    else:
        # Single-process mode: use primary GPU or DataParallel
        if hasattr(args, 'gpu_list') and len(args.gpu_list) > 0:
            gpu_list = args.gpu_list
            device = torch.device(f"cuda:{gpu_list[0]}")
            if use_data_parallel:
                logger.info(f"Using DataParallel with GPUs: {gpu_list}")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Requested compute dtype (for autocast). For AMP we generally keep model params in fp32.
    requested_dtype = getattr(torch, args.float) if hasattr(args, 'float') else torch.bfloat16
    model_param_dtype = torch.float32

    model = model.to(device=device, dtype=model_param_dtype)
    logger.info(f"Model moved to {device} with param dtype={model_param_dtype} (requested compute dtype={requested_dtype})")
    
    if distributed:
        device_id = args.gpu_list[rank] if hasattr(args, 'gpu_list') else rank
        model = DDP(model, device_ids=[device_id], find_unused_parameters=True)
    elif use_data_parallel and hasattr(args, 'gpu_list'):
        # Use simple DataParallel for multi-GPU single-process
        model = nn.DataParallel(model, device_ids=args.gpu_list)

    optimizer = model.module.get_optimizer() if hasattr(model, 'module') else model.get_optimizer()
    exp_dir = model.module.exp_dir if hasattr(model, 'module') else model.exp_dir
    log_dir = exp_dir / "tensorboard"
    
    # Mixed precision training setup
    # - Autocast can use fp16 or bf16
    # - GradScaler is only required/supported for fp16 (bf16 does not need scaling)
    amp_dtype = requested_dtype if requested_dtype in (torch.float16, torch.bfloat16) else None
    use_amp = bool(getattr(args, 'use_amp', True)) and torch.cuda.is_available() and (amp_dtype is not None)
    use_grad_scaler = use_amp and (amp_dtype == torch.float16)
    try:
        scaler = GradScaler('cuda', enabled=use_grad_scaler)
    except TypeError:
        scaler = GradScaler(enabled=use_grad_scaler)
    if use_amp and rank == 0:
        logger.info(f"AMP enabled (autocast dtype={amp_dtype}, grad_scaler={'on' if use_grad_scaler else 'off'})")
    
    # Gradient accumulation for effective larger batch sizes
    grad_accum_steps = getattr(args, 'grad_accum_steps', 1)
    if grad_accum_steps > 1 and rank == 0:
        logger.info(f"Gradient accumulation: {grad_accum_steps} steps (effective batch = {grad_accum_steps}x)")
    
    writer = None
    if rank == 0:
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))
        logger.info(f"Logging to {log_dir}")

    train_loader = data_module.train_dataloader(use_sampler=True, rank=rank, num_replicas=world_size)
    val_loader = data_module.val_dataloader(use_sampler=True, rank=rank, num_replicas=world_size)

    # Measure dataloader initialization time (can be slow with many workers)
    import time
    t0 = time.perf_counter()
    _ = len(train_loader) if hasattr(train_loader, '__len__') else None
    t1 = time.perf_counter()
    logger.info(f"Train DataLoader initialized in {t1-t0:.3f}s; batches: {len(train_loader) if hasattr(train_loader, '__len__') else 'unknown'}")

    best_val_loss = float('inf')
    global_step = 0
    # Best metric for selecting checkpoint: prefer validation SMILES validity when available
    best_validity = -1.0

    def move_to_device(item, device, dtype=None):
        """Recursively move tensors in nested structures to `device` and optionally cast dtype."""
        if torch.is_tensor(item):
            if dtype is not None:
                return item.to(device=device, dtype=dtype, non_blocking=True)
            else:
                return item.to(device, non_blocking=True)
        elif isinstance(item, dict):
            return {k: move_to_device(v, device, dtype) for k, v in item.items()}
        elif isinstance(item, (list, tuple)):
            mapped = [move_to_device(x, device, dtype) for x in item]
            return type(item)(mapped)
        else:
            return item

    for epoch in range(args.epochs):
        if hasattr(train_loader.batch_sampler, 'set_epoch'):
            train_loader.batch_sampler.set_epoch(epoch)
        
        model.train()
        train_metrics = {}
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", disable=(rank != 0))
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device and cast dtype
            # Note: DataParallel requires inputs on primary GPU, then scatters to other GPUs
            # This means primary GPU will have higher memory usage in DataParallel mode
            # Keep batch floats in fp32; autocast will cast ops as needed.
            batch = move_to_device(batch, device, dtype=torch.float32)
            
            # Forward pass with AMP autocast
            try:
                autocast_context = autocast('cuda', dtype=amp_dtype, enabled=use_amp)
            except TypeError:
                # Older torch: autocast may not accept dtype/device_type
                autocast_context = autocast(enabled=use_amp)
            with autocast_context:
                will_step = ((batch_idx + 1) % grad_accum_steps == 0)
                optimizer_step_idx = (global_step + 1) if will_step else None
                loss, metrics = (model.module.common_step if hasattr(model, 'module') else model.common_step)(
                    batch, "train", batch_idx, current_epoch=epoch, optimizer_step_idx=optimizer_step_idx
                )
                # Scale loss for gradient accumulation
                loss = loss / grad_accum_steps
            
            # Backward (GradScaler only for fp16)
            if use_grad_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights every grad_accum_steps
            if (batch_idx + 1) % grad_accum_steps == 0:
                if getattr(args, 'grad_clip', 0) > 0:
                    if use_grad_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                
                global_step += 1
                # Create checkpoint dir if not exists (do this once early)
                ckpt_path = exp_dir / "checkpoints"
                ckpt_path.mkdir(parents=True, exist_ok=True)

                # Periodic checkpointing by step
                checkpoint_every = getattr(args, 'checkpoint_every', 10000)
                if checkpoint_every > 0 and (global_step % checkpoint_every == 0) and rank == 0:
                    save_dict = {
                        'epoch': epoch,
                        'global_step': global_step,
                        'model_state_dict': (model.module.state_dict() if hasattr(model, 'module') else model.state_dict()),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'hyper_parameters': (model.module.hparams if hasattr(model, 'module') else model.hparams),
                    }
                    torch.save(save_dict, ckpt_path / f"last_step_{global_step}.ckpt")
                    torch.save(save_dict, ckpt_path / "last.ckpt")
                if writer:
                    for k, v in metrics.items():
                        writer.add_scalar(f"train/{k}", v, global_step)
                    pbar.set_postfix({"loss": (loss.item() * grad_accum_steps)})

        # Validation
        model.eval()
        val_metrics_list = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                batch = move_to_device(batch, device, dtype=torch.float32)
                try:
                    autocast_context = autocast('cuda', dtype=amp_dtype, enabled=use_amp)
                except TypeError:
                    autocast_context = autocast(enabled=use_amp)
                with autocast_context:
                    val_loss, metrics = (model.module.common_step if hasattr(model, 'module') else model.common_step)(
                        batch, "val", batch_idx, current_epoch=epoch, optimizer_step_idx=None
                    )
                val_metrics_list.append(metrics)

        if distributed:
            # Aggregate metrics across processes (simplified: only rank 0 logs)
            pass

        if writer:
            avg_val_metrics = {}
            for k in val_metrics_list[0].keys():
                avg_val_metrics[k] = float(np.mean([m[k] for m in val_metrics_list]))
            
            for k, v in avg_val_metrics.items():
                writer.add_scalar(f"val/{k}", v, epoch)
            
            val_loss = avg_val_metrics.get("val_loss", float('inf'))
            val_validity = avg_val_metrics.get('val_perc_of_valid', None)
            logger.info(f"Epoch {epoch} finished. Val Loss: {val_loss:.4f}")

            # Checkpointing
            ckpt_path = exp_dir / "checkpoints"
            ckpt_path.mkdir(parents=True, exist_ok=True)

            save_dict = {
                'epoch': epoch,
                'model_state_dict': (model.module.state_dict() if hasattr(model, 'module') else model.state_dict()),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'hyper_parameters': (model.module.hparams if hasattr(model, 'module') else model.hparams),
            }
            if val_validity is not None:
                save_dict['val_perc_of_valid'] = val_validity

            # Always update last.ckpt at epoch end
            torch.save(save_dict, ckpt_path / "last.ckpt")

            # Best model selection: prefer validation SMILES validity if available
            if val_validity is not None:
                if val_validity > best_validity:
                    best_validity = val_validity
                    torch.save(save_dict, ckpt_path / "best.ckpt")
                    logger.info(f"New best model (by validity={val_validity:.2f}%) saved at epoch {epoch}")
            else:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(save_dict, ckpt_path / "best.ckpt")
                    logger.info(f"New best model saved at epoch {epoch}")

    if distributed:
        dist.destroy_process_group()

def main():
    args = argparse_config_train()
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = True
    
    # Set memory allocator config to reduce fragmentation
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    # Fast mode: drastically simplify model to speed up iterations
    if getattr(args, 'fast_mode', False):
        args.use_folding = False
        args.triangle_every_k = 0
        args.num_decoder_layers = min(args.num_decoder_layers, 2)
        args.num_heads_decoder = min(args.num_heads_decoder, 4)
        args.decoder_hidd_dim = min(args.decoder_hidd_dim, 256)

    if getattr(args, 'augment_smiles', False):
        args.randomize_smiles = True
        args.sample_smiles = True

    if args.data_dir is not None:
        experiments_diffusion = Path(args.data_dir) / 'experiments' / 'diffusion'
        if experiments_diffusion.exists():
            args.data_dir = experiments_diffusion

    exp_dir = ModelGenerator.get_exp_dir(
        exp_dir=None, output_dir=args.output_dir,
        exp_dir_prefix=args.exp_dir_prefix, split=args.split)

    data_module = setup_dataloader(**vars(args))

    # --- Load Model from Checkpoint or Initialize New ---
    if args.load:
        # Simplified checkpoint finding for manual loop
        if args.best:
            last_checkpoint_path = exp_dir / "checkpoints/best.ckpt"
        else:
            last_checkpoint_path = exp_dir / "checkpoints/last.ckpt"
            
        if not last_checkpoint_path.exists():
            # Fallback to legacy structure if needed
            legacy_paths = list(exp_dir.glob("lightning_logs/version_*/checkpoints/*.ckpt"))
            if legacy_paths:
                last_checkpoint_path = sorted(legacy_paths)[-1]
            else:
                raise ValueError(f'{last_checkpoint_path=} not found')

        model = ModelGenerator.load_from_checkpoint(
            last_checkpoint_path,
            max_size_batch=args.max_size_batch,
            batch_volume=args.batch_volume,
            float=args.float,
            seed=args.seed,
            learning_rate=args.learning_rate,
            tokenizer_json_name=args.tokenizer_json_name,
            seq_embedding_dim=data_module.get_sequence_embedding_dim(),
        )
    else:
        params = vars(args)
        params['seq_embedding_dim'] = data_module.get_sequence_embedding_dim()
        model = ModelGenerator(**params)

    # Compile model for 2-3x speedup (PyTorch 2.0+)
    if getattr(args, 'compile_model', False) and hasattr(torch, 'compile'):
        logger.info("Compiling model with torch.compile (first batch will be slow)...")
        model = torch.compile(model)

    # --- GPU parsing & launch logic (simplified) ---
    def parse_gpu_list(gpus_arg):
        s = str(gpus_arg)
        if s.startswith('[') and s.endswith(']'):
            s = s[1:-1]
        if ',' in s:
            return [int(x.strip()) for x in s.split(',') if x.strip() != '']
        if s.isdigit():
            return [int(s)]
        # fallback: use available GPUs
        return list(range(torch.cuda.device_count())) or [0]

    gpu_list = parse_gpu_list(args.gpus)
    args.gpu_list = gpu_list
    # Simple decision: prefer multi-process DDP when available and not explicitly asked
    use_single_process = getattr(args, 'single_process', False)

    if use_single_process and len(gpu_list) > 1:
        logger.info("Single-process mode enabled: using DataParallel fallback")
        args.use_data_parallel = True
        args.gpu_list = gpu_list
        # auto-tune workers a bit for multi-gpu single process
        if args.num_workers < 4:
            args.num_workers = max(8, len(gpu_list) * 4)
            data_module.num_workers = args.num_workers
            logger.info(f"Auto-tuned num_workers to {args.num_workers} for multi-GPU efficiency")

    world_size = 1 if use_single_process else len(gpu_list)

    if world_size > 1 and not use_single_process:
        # spawn one process per GPU (DDP) — the clean, fast path for multi-GPU training
        mp.spawn(train_manual, args=(world_size, args, data_module, model), nprocs=world_size, join=True)
    else:
        train_manual(0, 1, args, data_module, model)

if __name__ == "__main__":
    main()
