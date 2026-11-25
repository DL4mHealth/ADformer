Dataset name    ADFTD resting-state and photic-stimulation EEG
RS dataset      https://openneuro.org/datasets/ds004504/versions/1.0.9
PS dataset      https://openneuro.org/datasets/ds006036/versions/1.1.0
RS paper        https://doi.org/10.3390/data8060095
PS paper        https://doi.org/10.3390/data10050064
Shortname       ADFTD

I. EEG Preprocessing Steps

1. Run this notebook directly from the directory containing ADFTD-RS/ and ADFTD-PS/. It reads participant_id and Group from ADFTD-PS/participants.tsv to generate labels and creates its own Processed/128Hz/ADFTD/ output. Keep the original sub-XXX/eeg/ and derivatives/ folders in both dataset directories, with each external .fdt beside its .set. The raw EEG is used for alignment and the official derivatives supply the output signal.
2. For each subject ID, find candidate time offsets from short, changing patterns in the raw EEG. An overlap must span at least 0.1 seconds and match on every channel within 0.001 microvolts at every sample of the shared interval. If no overlap is detected, append PS after RS. If the waveforms support conflicting offsets or a shared block cannot be explained by one offset, the notebook stops and prints the subject ID.
3. Use each derivative's clean_sample_mask to place its retained samples on the aligned timeline. Keep one sample per acquisition time, in chronological order. Use PS when both derivatives retained a sample, and keep either recording's unique samples. The same rule applies when one recording contains the other. In the linked versions, the PS file for sub-086 contains the complete raw RS plus unmarked time before and after it. Its unique retained samples are included. No photic stimulus was identified for this subject.
4. After merging, remove 10 seconds from each end of the combined array at the native sampling rate, then resample the array once to 128 Hz. Each subject produces one file. No epoching is applied.

II. Output Format

Processed/128Hz/ADFTD/Feature/feature_01.npy through feature_88.npy for the linked versions
    Shape (T, 19), with time in rows and EEG channels in RS channel order. Values are in volts.
Processed/128Hz/ADFTD/Label/label.npy
    Shape (88, 2) for the linked versions. Each row contains [disease_id, subject_id].
    Disease IDs are 0 for HC, 1 for AD and 2 for FTD. Subject IDs follow the BIDS folder numbers.
