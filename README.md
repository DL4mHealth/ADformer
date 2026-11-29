<div align="center">

# ADformer: A Multi-Granularity Spatial-Temporal Transformer for EEG-Based Alzheimer Detection (IEEE Journal of Biomedical and Health Informatics 2026)

[![arXiv](https://img.shields.io/badge/arXiv-2409.00032-B31B1B)](https://arxiv.org/abs/2409.00032)
[![IEEE JBHI](https://img.shields.io/badge/Paper-IEEE%20JBHI-00629B)](https://doi.org/10.1109/JBHI.2026.3757614)
[![Datasets](https://img.shields.io/badge/Google%20Drive-Datasets-2E7D32)](https://drive.google.com/drive/folders/18gOTJdmtQK4tQ1GcsB-adgpodC8k6P5I?usp=sharing)
[![GitHub stars](https://img.shields.io/github/stars/DL4mHealth/ADformer)](https://github.com/DL4mHealth/ADformer/stargazers)

#### [Yihe Wang](https://scholar.google.com/citations?user=1JRRcVkAAAAJ&hl=en), [Nadia Mammone](https://scholar.google.com/citations?user=JChtCEMAAAAJ&hl=it), [Darina Petrovsky](https://scholars.duke.edu/person/darina.petrovsky), [Alexandros T. Tzallas](https://scholar.google.com/citations?user=Jrpqo_QAAAAJ&hl=en), [Francesco C. Morabito](https://scholar.google.com/citations?user=CRNR5KQAAAAJ&hl=en), [Xiang Zhang](https://xiangzhang.info/)

</div>


## Overview
ADformer is a Transformer-based end-to-end EEG classification model that learns multi-granularity spatial-temporal representations for Alzheimer's disease detection.
![ADformer architecture](figs/ADformer_structure.jpg)
a) ADformer architecture. ADformer processes each EEG window through parallel temporal and spatial branches and combines their outputs to predict the class label.
b) Cross-channel patch embedding. For each patch length, the temporal branch divides an augmented EEG window into non-overlapping patches. 
Each patch spans all electrodes and captures their activity over the same time interval. 
The branch projects each patch into a token and adds embeddings that encode its position in the window and its temporal scale.
c) Whole-series channel embedding. At each spatial scale, the spatial branch adds channel embeddings to an augmented EEG window to identify the electrodes. 
A linear projection mixes the electrode signals into a scale-specific number of pseudo-channels. 
The branch embeds the full time course of each pseudo-channel as a single token and adds an embedding that identifies its spatial scale.
d–e) Temporal and spatial self-attention. Within each scale, self-attention learns relationships among temporal patches in panel d and among pseudo-channels in panel e. 
One router token summarizes each scale. 
Within each branch, only the routers attend to one another across scales, which reduces computation and memory use.


## Datasets
![Processed dataset statistics](figs/processed_datasets.png)

The CAUEEG count of 1,187 refers to EEG recordings. Some participants contribute more than one recording.

- **ADFTD** — [Resting state (RS), v1.0.9](https://openneuro.org/datasets/ds004504/versions/1.0.9) and [photic stimulation (PS), v1.1.0](https://openneuro.org/datasets/ds006036/versions/1.1.0)
- **CNBPM** — Private dataset. Contact the authors of the [cohort paper](https://doi.org/10.1016/j.neucom.2018.09.071).
- **P-ADIC** — [Download from Dryad](https://doi.org/10.5061/dryad.8gtht76pw)
- **CAUEEG** — [Request access](https://github.com/ipis-mjkim/caueeg-dataset#dataset-access)

> **ADFTD subject IDs.** The paper pairs RS v1.0.9 with PS v1.1.0. Earlier PS releases use IDs that do not consistently match the RS IDs. If you merged an older release by subject ID, recordings from the same person can appear in both training and testing and cause potential information leakage.

### Preparing the data

Use the [preprocessing notebooks](data_preprocessing/) for each dataset or download the available [processed data](https://drive.google.com/drive/folders/18gOTJdmtQK4tQ1GcsB-adgpodC8k6P5I?usp=sharing). Obtain CNBPM and CAUEEG through their respective providers. For merged ADFTD, keep both the original EEG and the cleaned derivatives. The notebook finds overlap in the original RS and PS signals, uses the retained-sample masks to identify shared time points in the derivatives, and trims 10 seconds from each end of the merged recording.

Place the processed files under `dataset/128Hz/<DATASET>/`. For example, the ADFTD loader expects:

```text
dataset/128Hz/ADFTD/Feature/feature_01.npy
dataset/128Hz/ADFTD/Label/label.npy
```

Each feature file stores one continuous recording as a `(time, channels)` array. Each row of `label.npy` contains `[class_label, subject_id]`. The loader cuts the recordings into windows and applies channel-wise z-score normalization. By default, a window contains 128 time points (1 second) with 50% overlap. Change `--segment_length` or `--overlapping` to try another setting with the same files.

## Requirements

We use Python 3.8 and PyTorch 2.0.0 with CUDA 11.8 in the paper. Install the dependencies from the repository root:

```bash
pip install -r requirements.txt
```

The BIOT baseline also uses `linear-attention-transformer` and the [official BIOT weights](https://github.com/ycq091044/BIOT). Its checkpoint path is `checkpoints/BIOT/pretrain_biot/BIOT/EEG-six-datasets-18-channels.ckpt`.

## Run Experiments

### Run one experiment

From the repository root, run ADformer on ADFTD for AD vs. HC with:

```bash
python -u run.py --method ADformer --task_name supervised --model ADformer --is_training 1 \
  --model_id S-ADFTD-ADHC --data MultiDatasets --root_path ./dataset/128Hz/ \
  --training_datasets ADFTD --testing_datasets ADFTD --classify_choice ad_vs_hc \
  --segment_length 128 --overlapping 0.5 --patch_len_list 2 --up_dim_list 19,19,19,19 \
  --e_layers 6 --n_heads 8 --d_model 128 --d_ff 256 --batch_size 512 \
  --learning_rate 0.0001 --train_epochs 200 --patience 15 --swa --itr 5 --devices 0
```

The paper uses five 60/20/20 train/validation/test splits grouped by subject ID. The example runs seeds 41–45 and selects the checkpoint with the highest validation sample-level F1 in each run. For a single run, use `--itr 1`. To train on physical GPUs 2 and 3, prefix the command with `CUDA_VISIBLE_DEVICES=2,3` and set `--devices 0,1` in the command.

### Run the paper’s tasks

The first two scripts below each run ADFTD, CNBPM, P-ADIC, and CAUEEG in sequence. The third uses the separately prepared `dataset/128Hz/CAUEEG-Dementia/` folder. To run just one dataset, copy its command from the relevant script.

```bash
# AD vs. HC (dementia vs. HC on CAUEEG)
bash scripts/ADformer/supervised/ADformer/AD-VS-HC/S-1.sh

# Multi-class classification using all diagnostic groups in each dataset
bash scripts/ADformer/supervised/ADformer/Multi-Class/S-1.sh

# HC vs. AD vs. vascular dementia on CAUEEG
bash scripts/ADformer/supervised/ADformer/HC-AD-VD/S-1.sh
```

Use [meta_run_baselines_adhc_multi.sh](meta_run_baselines_adhc_multi.sh) for the baseline comparisons, [meta_run_ablation.sh](meta_run_ablation.sh) for the attention and branch ablations, and [meta_run_additional.sh](meta_run_additional.sh) for the parameter studies. [meta_run_adformer.sh](meta_run_adformer.sh) groups several ADformer classification runs, including AD vs. non-AD and HC vs. abnormal.

### Find checkpoints and results

Each seed saves its model under `checkpoints/<method>/<task_name>/<model>/<model_id>/<setting>/checkpoint.pth`. Sample- and subject-level validation and test metrics are written to `results/<method>/<task_name>/<model>/<model_id>/results.txt`, followed by the mean and standard deviation across runs. For the ADFTD example, open `results/ADformer/supervised/ADformer/S-ADFTD-ADHC/results.txt`.


## Citation

If you find this repo useful, please star our project and cite our paper.

```
@article{wang2026adformer,
  title={ADformer: A multi-granularity spatial-temporal transformer for EEG-based Alzheimer detection},
  author={Wang, Yihe and Mammone, Nadia and Petrovsky, Darina and Tzallas, Alexandros T and Morabito, Francesco C and Zhang, Xiang},
  journal={IEEE Journal of Biomedical and Health Informatics},
  year={2026},
  publisher={IEEE}
}
```


## Acknowledgements

We thank the ADFTD, CNBPM, P-ADIC, and CAUEEG teams for collecting the EEG recordings used in this study and making them available to researchers. We also thank the baseline authors for sharing their implementations and the BIOT team for releasing its pretrained EEG weights.
