#!/usr/bin/env bash

set -euo pipefail

python code/MS2_v1/evaluate_binocular.py \
  --ms2_root datasets/MS2dataset \
  --restore_ckpt ckpt/thermostereo_v4_ms2_249k/thermostereo_v4_ms2_249000.pth \
  --model_name ThermoStereo \
  --split test_night
