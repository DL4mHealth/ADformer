import torch
import torch.nn as nn


class Jitter(nn.Module):
    # apply noise on each element
    def __init__(self, scale=0.1):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        if self.training:
            return x + torch.randn_like(x) * self.scale
        return x


class Flip(nn.Module):
    # left-right flip
    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = prob

    def forward(self, x):
        if self.training and torch.rand(1) < self.prob:
            return torch.flip(x, [-1])
        return x


class Shuffle(nn.Module):
    # shuffle channels order
    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = prob

    def forward(self, x):
        if self.training and torch.rand(1) < self.prob:
            B, C, T = x.shape
            perm = torch.randperm(C, device=x.device)
            return x[:, perm, :]
        return x


class TemporalMask(nn.Module):
    # Randomly mask a portion of timestamps across all channels
    def __init__(self, ratio=0.1):
        super().__init__()
        self.ratio = ratio

    def forward(self, x):
        if self.training:
            B, C, T = x.shape
            num_mask = int(T * self.ratio)
            indices = torch.randperm(T, device=x.device)[:num_mask]
            return x.index_fill(-1, indices, 0)
        return x


class PatchMask(nn.Module):
    """Mask whole time patches independently for each example, across all electrodes."""

    def __init__(self, ratio=0.2):
        super().__init__()
        if not 0 <= ratio <= 1:
            raise ValueError(f"Patch mask probability must be in [0, 1], got {ratio}")
        self.ratio = ratio

    def forward(self, x, patch_len=32):
        if not self.training or self.ratio == 0:
            return x
        if patch_len <= 0:
            raise ValueError(f"Patch length must be positive, got {patch_len}")
        length = x.size(-1)
        num_patches = (length + patch_len - 1) // patch_len
        mask = torch.rand(x.size(0), 1, num_patches, device=x.device) < self.ratio
        patch_ids = torch.arange(length, device=x.device) // patch_len
        return x.masked_fill(mask[..., patch_ids], 0)


class ChannelMask(nn.Module):
    # Randomly mask a portion of channels across all timestamps
    def __init__(self, ratio=0.1):
        super().__init__()
        self.ratio = ratio

    def forward(self, x):
        if self.training:
            B, C, T = x.shape
            num_mask = int(C * self.ratio)
            indices = torch.randperm(C, device=x.device)[:num_mask]
            return x.index_fill(1, indices, 0)
        return x


class FrequencyMask(nn.Module):
    def __init__(self, ratio=0.1):
        super().__init__()
        self.ratio = ratio

    def forward(self, x):
        if self.training:
            B, C, T = x.shape
            # Perform rfft
            x_fft = torch.fft.rfft(x, dim=-1)
            # Generate random indices for masking
            mask = torch.rand(x_fft.shape, device=x.device) > self.ratio
            # Apply mask
            x_fft = x_fft * mask
            # Perform inverse rfft
            x = torch.fft.irfft(x_fft, n=T, dim=-1)
        return x


def get_augmentation(augmentation):
    name = augmentation.strip()
    if name == "none":
        return nn.Identity()
    kinds = {
        "jitter": Jitter, "flip": Flip, "shuffle": Shuffle, "frequency": FrequencyMask,
        "mask": TemporalMask, "patch": PatchMask, "channel": ChannelMask, "drop": nn.Dropout,
    }
    for prefix, layer in kinds.items():
        if name.startswith(prefix):
            value = name[len(prefix):]
            if value:
                return layer(float(value))
            return nn.Dropout(0.1) if prefix == "drop" else layer()
    raise ValueError(f"Unknown augmentation {augmentation!r}")
