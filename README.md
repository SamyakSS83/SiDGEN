# SiDGEN - Structure-informed Drug Generation
![SiDGEN architecture](figures/architecture.png)



**Based on:** This codebase builds upon and modifies code from [ProtoBind-Diff](https://github.com/gero-science/ProtoBind-Diff/tree/main).

---

## Table of Contents
- [Installation](#installation)
- [Model Training](#model-training)
- [Common Issues & Solutions](#common-issues--solutions)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Acknowledgments](#acknowledgments)
---

## Installation

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended: 40GB+ VRAM for training)
- 64GB+ RAM (for ESM embedding generation)
- PyTorch 2.0+ (for torch.compile support)


### Step 1: Create Environment
We recommend using micromamba or conda:

```bash
# Using micromamba (faster)
micromamba create -n sidgen python=3.10 -c conda-forge
micromamba activate sidgen

# OR using conda
conda create -n sidgen python=3.10
conda activate sidgen
```

### Step 2: Install PyTorch
Install PyTorch with CUDA support (check [pytorch.org](https://pytorch.org) for your specific CUDA version):

```bash
# For CUDA 12.1 (example)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# For CUDA 11.8 (example)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 3: Install Dependencies
```bash
# Install the package in development mode
pip install -e .
```

**Key dependencies include:**
- `torch` (≥2.0 for best performance)
- `transformers` (for ESM protein embeddings)
- `rdkit` (for molecular operations)
- `pandas`, `numpy`, `scipy`
- `tqdm`, `tensorboard`
- `easydict`, `pyyaml`

---

## Model Training

Training the model involves a three-step pipeline: 
1. Downloading the dataset
2. Pre-processing the data to generate embeddings and similarity matrices
3. Running the training script with a configuration file

### Step 1: Download Raw Data

First, download the necessary dataset files (protein/ligand pairs, tokenizer, etc.) from Hugging Face Hub.

**Run the command:**
```bash
python scripts/download.py --output_dir ./data/experiments/diffusion
```

This will create a directory containing the raw `data.csv` and other necessary files.

**What it downloads:**
- Raw protein-ligand binding data
- Tokenizer JSON for SMILES
- Categorical mappings
- Pre-trained model checkpoints (optional)

---

### Step 2: Pre-process Data

Next, you need to generate protein embeddings and a molecular similarity matrix from the raw data. This script performs both of these tasks.

 **Note:** This is a computationally intensive step. Calculating the ESM embeddings requires a GPU and at least 64 GB of RAM (depending on the size of the `categorical_mappings.json` file).

**Run the command:**
```bash
python scripts/esm_and_sim_matrix.py \
  --data_dir ./data/experiments/diffusion \
  --out_dir ./data/experiments/diffusion
```

This uses the files in the `--data_dir` and saves the new files:
- `all_prots_*.pt` (protein ESM embeddings)
- `all_smiles_sparse_*.npz` (Tanimoto similarity matrix)

**Processing time:** Expect 1-4 hours depending on dataset size and GPU.

**Requirements:**
- GPU with 16GB+ VRAM
- 64GB+ system RAM
- ~50GB free disk space

---

### Step 3: Train the Model

Once preprocessing is complete, you can start training with the provided configuration.

**Basic training command:**
```bash
./train.sh \
  --gpus 0,1 \
  --epochs 10 \
  --exp_dir_prefix my_experiment
```

**With all optimizations enabled (recommended):**
```bash
./train.sh \
  --gpus 0,1 \
  --compile_model \
  --grad_accum_steps 2 \
  --num_workers 12 \
  --epochs 10 \
  --exp_dir_prefix my_experiment
```

**Memory-efficient training (for smaller GPUs):**
```bash
./train.sh \
  --gpus 0 \
  --batch_volume 6000 \
  --grad_accum_steps 4 \
  --epochs 10 \
  --exp_dir_prefix my_experiment
```

**Training outputs:**

Training outputs are written under the experiment directory:
- Experiment dir: `<output_dir>/<split>/<exp_dir_prefix>/`
- Checkpoints: `<output_dir>/<split>/<exp_dir_prefix>/checkpoints/`
- Logs: `<output_dir>/<split>/<exp_dir_prefix>/tensorboard/`

By default (see `configs/masked_diffusion.yaml`), `output_dir=./runs/sidgen` and `split=RANDOM`.

- Metrics: Console and TensorBoard

**Monitor training:**
```bash
# In another terminal
tensorboard --logdir <output_dir>/<split>/<exp_dir_prefix>/tensorboard/

```

---

## Common Issues & Solutions

### "CUDA out of memory"
1. Enable AMP (default): remove `--no_amp` if you added it
2. Reduce batch size: `--batch_volume 6000`
3. Increase gradient accumulation: `--grad_accum_steps 4`
4. Use single GPU: `--gpus 0`



### "Training is slow"
1. Enable torch.compile: `--compile_model`
2. Ensure AMP is on (default)
3. Use multiple GPUs: `--gpus 0,1,2,3`
4. Increase workers: `--num_workers 16`


### "Multiprocessing errors"
Use single-process mode for debugging:
```bash
./train.sh --single_process --gpus 0 --epochs 1
```

### "ESM embedding fails (out of RAM)"
- Requires 64GB+ RAM
- Process smaller batches or use a machine with more RAM
- Consider using cloud compute (AWS, GCP) with high-memory instances

---

## Configuration

Default configuration is in `configs/masked_diffusion.yaml`. Key parameters:

**Model architecture:**
- `num_decoder_layers`: Number of decoder layers (default: 3)
- `decoder_hidd_dim`: Hidden dimension (default: 512)
- `num_heads_decoder`: Attention heads (default: 8)
- `use_folding`: Enable structural folding module
- `triangle_every_k`: Triangle update frequency

**Training:**
- `batch_volume`: Max batch_size × seq_len² (default: 288000)
- `max_size_batch`: Max batch size (default: 16)
- `learning_rate`: Learning rate (default: 1e-5)
- `epochs`: Number of epochs (default: 10)

**Data:**
- `split`: Data splitting method (RANDOM)
- `valid_fraction`: Validation split (default: 0.1)
- `test_fraction`: Test split (default: 0.1)

You can override any config parameter via command line:
```bash
./train.sh --gpus 0 --learning_rate 5e-5 --batch_volume 150000 --epochs 10
```

---

## Evaluation

To evaluate a trained model:

```bash
./eval.sh \
  --exp_dir_prefix my_experiment \
  --load \
  --best \
  --gpus 0
```

This loads the best checkpoint and runs evaluation on the test set.

---

## Project Structure

```
SiDGEN/
├── sidgen/              # Main package
│   ├── train.py         # Training script
│   ├── model.py         # Model architecture
│   ├── decoder_rope.py  # Decoder with RoPE
│   ├── triangle.py      # Folding/triangle modules
│   ├── data_loader.py   # Data loading
│   ├── parsers.py       # CLI arguments
│   └── ...
├── scripts/             # Utility scripts
│   ├── download.py      # Download dataset
│   ├── esm_and_sim_matrix.py  # Preprocessing
│   └── ...
├── configs/             # Configuration files
│   └── masked_diffusion.yaml
├── train.sh             # Training wrapper
├── eval.sh              # Evaluation wrapper
├── pyproject.toml       # Package metadata
└── README.md            # This file

```


### Distributed Training (Multiple Nodes)

For multi-node training, use torchrun:

```bash
torchrun \
  --nnodes=2 \
  --nproc_per_node=4 \
  --node_rank=0 \
  --master_addr="192.168.1.1" \
  --master_port=29500 \
  sidgen/train.py \
  --yaml configs/masked_diffusion.yaml \
  --epochs 10
```


## Acknowledgments

This codebase builds upon and modifies code from:
- [ProtoBind-Diff](https://github.com/gero-science/ProtoBind-Diff/tree/main) - Original dataloader, models and diffusion framework
- [MolCraft](https://github.com/GenSI-THUAIR/MolCRAFT/) - Scripts for Testing and diffusion framework
- [ESM](https://github.com/facebookresearch/esm) - Protein language models
- [RDKit](https://www.rdkit.org/) - Molecular operations



---

