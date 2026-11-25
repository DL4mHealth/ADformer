#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"

# ADformer
bash -e ./scripts/ADformer/supervised/ADformer/AD-VS-HC/S-1.sh
bash -e ./scripts/ADformer/supervised/ADformer/AD-VS-NonAD/S-1.sh
bash -e ./scripts/ADformer/supervised/ADformer/HC-VS-Abnormal/S-1.sh
bash -e ./scripts/ADformer/supervised/ADformer/Multi-Class/S-1.sh
