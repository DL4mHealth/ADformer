#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"

# BIOT
bash -e ./scripts/BIOT/supervised/BIOT/AD-VS-HC/S-1.sh
bash -e ./scripts/BIOT/supervised/BIOT/Multi-Class/S-1.sh

# Conformer
bash -e ./scripts/Conformer/supervised/Conformer/AD-VS-HC/S-1.sh
bash -e ./scripts/Conformer/supervised/Conformer/Multi-Class/S-1.sh

# EEGNet
bash -e ./scripts/EEGNet/supervised/EEGNet/AD-VS-HC/S-1.sh
bash -e ./scripts/EEGNet/supervised/EEGNet/Multi-Class/S-1.sh

# EEGInception
bash -e ./scripts/EEGInception/supervised/EEGInception/AD-VS-HC/S-1.sh
bash -e ./scripts/EEGInception/supervised/EEGInception/Multi-Class/S-1.sh

# Medformer
bash -e ./scripts/Medformer/supervised/ADformer/AD-VS-HC/S-1.sh
bash -e ./scripts/Medformer/supervised/ADformer/Multi-Class/S-1.sh

# MedGNN
bash -e ./scripts/MedGNN/supervised/MedGNN/AD-VS-HC/S-1.sh
bash -e ./scripts/MedGNN/supervised/MedGNN/Multi-Class/S-1.sh

# Transformer
bash -e ./scripts/Transformer/supervised/Transformer/AD-VS-HC/S-1.sh
bash -e ./scripts/Transformer/supervised/Transformer/Multi-Class/S-1.sh

# ManualFeature
bash -e ./scripts/ManualFeature/supervised/ManualFeature/AD-VS-HC/S-1.sh
bash -e ./scripts/ManualFeature/supervised/ManualFeature/Multi-Class/S-1.sh

# ModernTCN
bash -e ./scripts/ModernTCN/supervised/ModernTCN/AD-VS-HC/S-1.sh
bash -e ./scripts/ModernTCN/supervised/ModernTCN/Multi-Class/S-1.sh
