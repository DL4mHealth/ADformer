#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"

# No Inter Attention
bash -e scripts/ADformer/supervised/ADformer/Ablation/No-Inter-Attention/S-1.sh

# No Temporal Block
bash -e scripts/ADformer/supervised/ADformer/Ablation/No-Temporal/S-1.sh

# No Spatial Block
bash -e scripts/ADformer/supervised/ADformer/Ablation/No-Spatial/S-1.sh
