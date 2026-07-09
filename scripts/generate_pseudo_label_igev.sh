#!/usr/bin/env bash

set -euo pipefail

python code/MS2_v1/pseudo_label_generate.py \
  --ms2_root datasets/MS2dataset \
  --restore_ckpt ckpt/teacher_igev/teacher_igev_ms2_249000.pth \
  --model_name IGEVStereo \
  --val_datasets MS2
