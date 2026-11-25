"""Thirty-one handcrafted features per EEG channel, in the original model's order."""
import torch
from torch import fft


def bandpass_filter(signal, fs, lowcut, highcut):
    n = signal.shape[1]
    freqs = fft.rfftfreq(n, d=1/fs, device=signal.device)
    keep = (freqs >= lowcut) & (freqs <= highcut)
    return fft.irfft(fft.rfft(signal, dim=1) * keep[None, :, None], n=n, dim=1)


def statistical_feature_extractor(x_enc):
    mean = x_enc.mean(dim=1)
    var = x_enc.var(dim=1, unbiased=False)
    std = x_enc.std(dim=1, unbiased=False)
    dev = x_enc - mean.unsqueeze(1)
    m2 = std.square() + 1e-9
    skew = dev.pow(3).mean(dim=1) / (m2.pow(1.5) + 1e-9)
    kurt = dev.pow(4).mean(dim=1) / (m2.square() + 1e-9) - 3
    q = torch.quantile(x_enc, x_enc.new_tensor([0.25, 0.75]), dim=1)
    # The historical classifier includes mean in both positions 1 and 9.
    return torch.stack((
        mean, var, skew, kurt, std, q[1] - q[0], x_enc.amax(dim=1),
        x_enc.amin(dim=1), mean, x_enc.median(dim=1).values,
    ), dim=1)


def compute_psd(x_enc, fs=128):
    return fft.rfft(x_enc, dim=1).abs().square()


def compute_band_power(psd, fs, band, freqs=None):
    if freqs is None:
        freqs = torch.linspace(0, fs/2, steps=psd.shape[1], device=psd.device)
    return psd[:, (freqs >= band[0]) & (freqs <= band[1]), :].sum(dim=1)


def power_feature_extractor(x_enc, fs, psd=None, freqs=None):
    if psd is None:
        psd = compute_psd(x_enc)
    if freqs is None:
        freqs = fft.rfftfreq(x_enc.shape[1], d=1/fs, device=x_enc.device)
    bands = ((0.5, 4), (4, 8), (8, 12), (12, 30))
    powers = [compute_band_power(psd, fs, band, freqs) for band in bands]
    total = psd.sum(dim=1) + 1e-9
    _, theta, alpha, beta = powers
    relative = [power / total for power in powers]
    return torch.stack((*powers, total, theta / (alpha + 1e-9), alpha / (beta + 1e-9), *relative), dim=1)


def _hilbert(x, dim=-1):
    n = x.shape[dim]
    h = x.new_zeros(n)
    h[0] = 1
    h[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    shape = [1] * x.ndim
    shape[dim] = n
    return fft.ifft(fft.fft(x, dim=dim) * h.view(shape), dim=dim)


def spectral_feature_extractor(x_enc, fs, rolloff=0.85, spectrum=None, freqs=None):
    if spectrum is None:
        spectrum = fft.rfft(x_enc, dim=1)
    if freqs is None:
        freqs = fft.rfftfreq(x_enc.shape[1], d=1/fs, device=x_enc.device, dtype=x_enc.dtype)
    mag = spectrum.abs()
    phase_coherence = torch.exp(1j * spectrum.angle()).mean(dim=1).abs()
    centroid = (freqs[:, None] * mag).sum(dim=1) / (mag.sum(dim=1) + 1e-8)
    cumulative = mag.cumsum(dim=1)

    def frequency_at_fraction(fraction):
        threshold = fraction * cumulative[:, -1:, :]
        index = (cumulative >= threshold).float().argmax(dim=1)
        return freqs[index]

    envelope = _hilbert(x_enc, dim=1).abs()
    return torch.stack((
        phase_coherence, centroid, frequency_at_fraction(rolloff), mag.amax(dim=1),
        mag.mean(dim=1), frequency_at_fraction(0.5), envelope.std(dim=1, unbiased=x_enc.shape[1] > 1),
    ), dim=1)


def cal_shannon_entropy(psd):
    p = psd / (psd.sum(dim=1, keepdim=True) + 1e-9)
    return -(p * (p + 1e-9).log2()).sum(dim=1)


def cal_tsallis_entropy(signal, q=2):
    p = signal / (signal.sum(dim=1, keepdim=True) + 1e-9)
    return (1 - p.pow(q).sum(dim=1)) / (q - 1)


def cal_spectral_entropy(psd):
    p = psd / (psd.sum(dim=1, keepdim=True) + 1e-9)
    return -(p * (p + 1e-9).log()).sum(dim=1)


def complexity_feature_extractor(x_enc, fs, psd=None):
    if psd is None:
        psd = compute_psd(x_enc)
    return torch.stack((cal_spectral_entropy(psd), cal_tsallis_entropy(psd), cal_shannon_entropy(psd)), dim=1)


def feature_extractor(x_enc, fs=128):
    """Map windows [batch, time, channel] to features [batch, 31, channel]."""
    spectrum = fft.rfft(x_enc, dim=1)
    psd = spectrum.abs().square()
    freqs = fft.rfftfreq(x_enc.shape[1], d=1/fs, device=x_enc.device, dtype=x_enc.dtype)
    return torch.cat((
        statistical_feature_extractor(x_enc),
        power_feature_extractor(x_enc, fs, psd, freqs),
        spectral_feature_extractor(x_enc, fs, spectrum=spectrum, freqs=freqs),
        complexity_feature_extractor(x_enc, fs, psd),
    ), dim=1)
