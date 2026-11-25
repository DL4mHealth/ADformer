"""Batch collation and public NumPy preprocessing helpers."""
import numpy as np
import torch

from data_provider.npy_windows import NpyWindows, Recording, feature_files, read_labels, window_step


def padding_mask(lengths, max_len=None):
    """True for valid time points, with one row per sample."""
    if max_len is None:
        max_len = int(lengths.max())
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


def collate_fn(data, max_len=None):
    """Return (float32 [B,T,C], labels [B,K], bool keep mask [B,T])."""
    features, labels = zip(*data)
    lengths = torch.tensor([x.shape[0] for x in features], dtype=torch.long)
    if max_len is None:
        max_len = int(lengths.max())
    if all(x.shape[0] == max_len for x in features):
        x = torch.stack(features).float()
    else:
        x = torch.zeros(len(features), max_len, features[0].shape[1], dtype=torch.float32)
        for row, sample in enumerate(features):
            n = min(sample.shape[0], max_len)
            x[row, :n] = sample[:n]
    return x, torch.stack(labels), padding_mask(lengths, max_len)


def bandpass_filter_func(signal, fs, lowcut, highcut):
    spectrum = np.fft.rfft(signal, axis=1)
    freqs = np.fft.rfftfreq(signal.shape[1], 1 / fs)
    spectrum[:, (freqs < lowcut) | (freqs > highcut)] = 0
    return np.fft.irfft(spectrum, n=signal.shape[1], axis=1)


def normalize_batch_ts(batch):
    return (batch - batch.mean(axis=1, keepdims=True)) / (batch.std(axis=1, keepdims=True) + 1e-8)


def split_eeg_segments(data, segment_length=128, overlapping=0.5):
    """Window a continuous (T,C) array. The returned view shares memory with the input."""
    step = window_step(segment_length, overlapping)
    if data.ndim != 2:
        raise ValueError(f"Expected (T, C), got {data.shape}")
    if len(data) < segment_length:
        return np.empty((0, segment_length, data.shape[1]), dtype=data.dtype)
    windows = np.lib.stride_tricks.sliding_window_view(data, segment_length, axis=0)
    return windows[::step].swapaxes(1, 2)


def load_data_by_ids(data_path, label_path, ids, segment_length=128, overlapping=0.5):
    """Eager compatibility interface for existing analysis notebooks."""
    labels, ids = read_labels(label_path), set(ids)
    recordings = [Recording(path, (labels[sid], sid)) for sid, path in feature_files(data_path) if sid in ids]
    dataset = NpyWindows(recordings, segment_length, overlapping, normalize=False)
    permutation = np.random.RandomState(42).permutation(len(dataset))
    return dataset.X[permutation], dataset.y[permutation]
