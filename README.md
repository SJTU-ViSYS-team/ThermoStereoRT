### ThermoStereo Release

This repository provides evaluation and pseudo-label generation for **ThermoStereo** on the **KAIST MS2** dataset, including pretrained checkpoints.

### Contents

- `code/MS2_v1/`: evaluation + pseudo label generation code
- `ckpt/`: pretrained checkpoints
- `scripts/`: bash scripts for evaluation / pseudo labels
- `datasets/`: dataset placeholder (dataset is not included)

### Installation (CUDA 11)

Conda (recommended):

```bash
conda env create -f environment.yaml
conda activate thermostereo
```

Pip (install CUDA-matching PyTorch first, then):

```bash
pip install -r requirements.txt
```

Optional (development): editable install from the repo root:

```bash
pip install -e .
```

### Dataset (KAIST MS2)

- Dataset page: `https://sites.google.com/view/multi-spectral-stereo-dataset`
- Official tools repo: `https://github.com/UkcheolShin/MS2-MultiSpectralStereoDataset`

Put the dataset at `datasets/MS2dataset/` (see `datasets/README.md`), or pass `--ms2_root /path/to/MS2dataset`.

### Evaluation (MS2)

Run from the **repo root**:

```bash
bash scripts/test_ms2_day.sh
bash scripts/test_ms2_night.sh
bash scripts/test_ms2_rain.sh
```

Or run directly:

```bash
python code/MS2_v1/evaluate_binocular.py \
  --ms2_root datasets/MS2dataset \
  --restore_ckpt ckpt/thermostereo_v4_ms2_249k/thermostereo_v4_ms2_249000.pth \
  --model_name ThermoStereo \
  --split test_day
```

### Pseudo labels (teacher)

Run from the **repo root**:

```bash
bash scripts/generate_pseudo_label_igev.sh
```

Outputs: `proj_depth/.../pseudo_label_selective_igev/*.npy` (mirrors the `depth_filtered` directory structure).

### Training (optional)

Training uses **torchrun** (DDP). Example 3-stage pipeline:

1) Pre-train on SceneFlow:

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nnodes=1 --nproc_per_node=1 --master_port=29501 \
  code/MS2_v1/train_binocular.py \
  --num_steps 150000 --batch_size 4 --validation_frequency 3000 --recordVisual_fre 1000 \
  --model_name ThermoStereo --lr 0.001 --image_size 256 640 \
  --train_datasets sceneflow --val_datasets sceneflow
```

2) Fine-tune on MS2 with pseudo labels (generate pseudo labels first):

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nnodes=1 --nproc_per_node=1 --master_port=29500 \
  code/MS2_v1/train_binocular.py \
  --ms2_root datasets/MS2dataset \
  --num_steps 100000 --batch_size 4 --validation_frequency 3000 --recordVisual_fre 1000 \
  --model_name ThermoStereo --lr 0.001 --image_size 256 640 \
  --train_datasets MS2 --val_datasets MS2 --pseudo_label \
  --restore_ckpt /path/to/sceneflow_checkpoint.pth
```

3) Fine-tune on MS2 with depth labels (from a checkpoint):

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --nnodes=1 --nproc_per_node=1 --master_port=29502 \
  code/MS2_v1/train_binocular.py \
  --ms2_root datasets/MS2dataset \
  --num_steps 250000 --batch_size 4 --validation_frequency 3000 --recordVisual_fre 1000 \
  --model_name ThermoStereo --lr 0.001 --image_size 256 640 \
  --train_datasets MS2 --val_datasets MS2 \
  --restore_ckpt /path/to/ms2_pseudo_checkpoint.pth --resume
```

### License

MIT License (see `LICENSE`).
