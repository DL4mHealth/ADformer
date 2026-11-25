Dataset name    A dataset of EEG recordings from: Alzheimer's disease, Frontotemporal dementia and Healthy subjects
Dataset link    https://openneuro.org/datasets/ds004504/versions/1.0.9
Paper link      https://doi.org/10.3390/data8060095
Shortname       ADFTD-RS

I. EEG Preprocessing Steps

1. Read participants.tsv from ADFTD-RS/ and the 88 preprocessed recordings from ADFTD-RS/derivatives/sub-XXX/eeg/.
2. Remove the first and last 10 seconds of each recording (5,000 samples at each end at 500 Hz).
3. Downsample each channel to 128 Hz and save one continuous array per subject.

II. Output Format

Processed/128Hz/ADFTD-RS/Feature/feature_01.npy through feature_88.npy
    Shape (T, 19), with time in rows and the original EEG channels in columns. Values are in volts.
Processed/128Hz/ADFTD-RS/Label/label.npy
    Shape (88, 2). Each row contains [disease_id, subject_id].
    Disease IDs are 0 for HC, 1 for AD and 2 for FTD. Subject IDs follow the BIDS folder numbers, 1 through 88.
