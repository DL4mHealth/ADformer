#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"

# Patch Length Study
bash -e scripts/ADformer/supervised/ADformer/Additional/Patch-Length-Study/S-1.sh

# Channel Number Study
bash -e scripts/ADformer/supervised/ADformer/Additional/Channel-Number-Study/S-1.sh

# Overlap Study
bash -e scripts/ADformer/supervised/ADformer/Additional/Overlap-Study/S-1.sh

# Length Study
bash -e scripts/ADformer/supervised/ADformer/Additional/Length-Study/S-1.sh
