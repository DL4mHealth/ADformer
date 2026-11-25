Dataset name    A complementary dataset of open-eyes EEG recordings in a photo-stimulation setting from: Alzheimer's disease, Frontotemporal dementia and Healthy subjects
Dataset link    https://openneuro.org/datasets/ds006036/versions/1.1.0
Paper link      https://doi.org/10.3390/data10050064
Shortname       ADFTD-PS

I. EEG Preprocessing Steps

1. Read participants.tsv from ADFTD-PS/ and the 88 preprocessed recordings from ADFTD-PS/derivatives/eeglab/sub-XXX/eeg/. Keep each .set with the matching .fdt in the same subject folder.
2. Remove the first and last 10 seconds of each recording (5,000 samples at each end at 500 Hz).
3. Downsample each channel to 128 Hz and save one continuous array per subject. This standalone export includes sub-086 and applies the same trimming to it as to the other PS files. Its event table has no identified photic stimulus.

II. Output Format

Processed/128Hz/ADFTD-PS/Feature/feature_01.npy through feature_88.npy
    Shape (T, 19), with time in rows and the original EEG channels in columns. Values are in volts.
Processed/128Hz/ADFTD-PS/Label/label.npy
    Shape (88, 2). Each row contains [disease_id, subject_id].
    Disease IDs are 0 for HC, 1 for AD and 2 for FTD. Subject IDs follow the BIDS folder numbers, 1 through 88.
