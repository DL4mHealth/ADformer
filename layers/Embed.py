import math
import random
import torch
import torch.nn as nn

from layers.Augmentation import PatchMask, get_augmentation


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000, mode="fixed"):
        super().__init__()
        if mode == "learnable":
            self.pe = nn.Parameter(torch.empty(1, max_len, d_model))
            nn.init.normal_(self.pe, std=0.02)
            return
        if mode != "fixed":
            raise ValueError(f"Embedding mode must be 'fixed' or 'learnable', got {mode!r}")
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):  # (batch_size, seq_len, enc_in)
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term[:d_model // 2])

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="fixed", freq="h"):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == "fixed" else nn.Embedding
        if freq == "t":
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = (
            self.minute_embed(x[:, :, 4]) if hasattr(self, "minute_embed") else 0.0
        )
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="timeF", freq="h"):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {"h": 4, "t": 5, "s": 6, "m": 1, "a": 1, "w": 2, "d": 3, "b": 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type="fixed", freq="h", dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = (
            TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
            if embed_type != "timeF"
            else TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = (
                self.value_embedding(x)
                + self.temporal_embedding(x_mark)
                + self.position_embedding(x)
            )
        return self.dropout(x)


class ShallowNetEmbedding(nn.Module):
    def __init__(self, c_in, d_model, dropout):
        super().__init__()

        self.shallow_net = nn.Sequential(
            nn.Conv2d(1, d_model, (1, 25), (1, 1)),
            nn.Conv2d(d_model, d_model, (c_in, 1), (1, 1)),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.AvgPool2d((1, 4), (1, 2)),
            nn.Dropout(dropout),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(d_model, d_model, (1, 1), stride=(1, 1)),
        )

    def forward(self, x):  # (batch_size, seq_len, enc_in)
        x = x.permute(0, 2, 1).unsqueeze(1)  # Shape becomes (B, 1, C, T)
        x = self.shallow_net(x)
        x = self.projection(x)
        # Rearrange the output to match the Transformer input format (B, patch_num, d_model)
        return x.flatten(2).transpose(1, 2)


class CrossChannelTokenEmbedding(nn.Module):  # (batch_size, 1, enc_in, seq_len)
    def __init__(self, c_in, l_patch, d_model, stride=None):
        super().__init__()
        if stride is None:
            stride = l_patch
        self.tokenConv = nn.Conv2d(
            in_channels=1,
            out_channels=d_model,
            kernel_size=(c_in, l_patch),
            stride=(1, stride),
            padding=0,
            padding_mode="circular",
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        x = self.tokenConv(x)
        return x  # (batch_size, d_model, enc_in, patch_num)


class UpDimensionChannelEmbedding(nn.Module):  # B x C x T
    def __init__(self, c_in, t_in, u_dim, d_model):
        super().__init__()
        self.u_dim = u_dim
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=u_dim,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.fc = nn.Linear(t_in, d_model)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        x = self.tokenConv(x)  # B x u_dim x T
        x = self.fc(x)  # B x u_dim x d_model
        return x


class TokenChannelEmbedding(nn.Module):
    def __init__(
        self,
        enc_in,
        seq_len,
        d_model,
        patch_len_list,
        up_dim_list,
        stride_list,
        dropout,
        augmentation=("none",),
        positional_embedding="fixed",
        channel_embedding="learnable",
        spatial_patch_len=32,
    ):
        super().__init__()
        self.patch_len_list = patch_len_list
        self.spatial_patch_len = spatial_patch_len
        self.paddings = nn.ModuleList(nn.ReplicationPad1d((0, stride)) for stride in stride_list)

        self.value_embeddings_t = nn.ModuleList(
            CrossChannelTokenEmbedding(enc_in, patch_len, d_model, stride)
            for patch_len, stride in zip(patch_len_list, stride_list)
        )
        self.value_embeddings_c = nn.ModuleList(
            UpDimensionChannelEmbedding(enc_in, seq_len, u_dim, d_model)
            for u_dim in up_dim_list
        )
        if patch_len_list:
            max_tokens = max(
                (seq_len + stride - patch_len) // stride + 1
                for patch_len, stride in zip(patch_len_list, stride_list)
            )
            self.position_embedding_t = PositionalEmbedding(d_model, max_tokens, positional_embedding)
        if up_dim_list:
            self.position_embedding_c = PositionalEmbedding(seq_len, enc_in, channel_embedding)
        self.augmentation = nn.ModuleList(get_augmentation(aug) for aug in augmentation)

        self.learnable_embeddings_t = nn.ParameterList(
            [nn.Parameter(torch.randn(1, d_model)) for _ in patch_len_list]
        )
        self.learnable_embeddings_c = nn.ParameterList(
            [nn.Parameter(torch.randn(1, d_model)) for _ in up_dim_list]
        )

    def _augment(self, x, patch_len):
        if not self.training:
            return x
        transform = random.choice(self.augmentation)
        if isinstance(transform, PatchMask):
            return transform(x, patch_len)
        return transform(x)

    def forward(self, x):
        channels = x.transpose(1, 2)  # [batch, channels, time]
        temporal = []
        for patch_len, padding, embedding, bias in zip(
            self.patch_len_list, self.paddings, self.value_embeddings_t, self.learnable_embeddings_t
        ):
            patches = padding(self._augment(channels, patch_len)).unsqueeze(1)
            tokens = embedding(patches).squeeze(2).transpose(1, 2)
            temporal.append(tokens + bias + self.position_embedding_t(tokens))

        spatial = []
        for embedding, bias in zip(self.value_embeddings_c, self.learnable_embeddings_c):
            values = self._augment(channels, self.spatial_patch_len) + self.position_embedding_c(channels)
            spatial.append(embedding(values) + bias)
        return temporal, spatial


class MultiResolutionData(nn.Module):
    def __init__(self, enc_in, resolution_list, stride_list):
        super().__init__()
        self.paddings = nn.ModuleList([nn.ReplicationPad1d((0, stride)) for stride in stride_list])

        self.multi_res = nn.ModuleList([
            nn.Conv1d(
                in_channels=enc_in,
                out_channels=enc_in,
                kernel_size=res,
                stride=res,
                padding=0,
                padding_mode='circular')
            for res in resolution_list
        ])

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x_list = []
        for l in range(len(self.multi_res)):
            out = self.paddings[l](x)
            out = self.multi_res[l](out)
            x_list.append(out)
        return x_list


class _SpectralLinear(nn.Module):
    """Complex affine projection with real-valued parameters for DataParallel."""

    def __init__(self, in_features, out_features):
        super().__init__()
        # Match the original real Linear initialization with a zero imaginary part.
        initial = nn.Linear(in_features, out_features)
        self.weight = nn.Parameter(torch.view_as_real(initial.weight.detach().to(torch.complex64)))
        self.bias = nn.Parameter(torch.view_as_real(initial.bias.detach().to(torch.complex64)))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for name in ("weight", "bias"):
            key = prefix + name
            saved = state_dict.get(key)
            if isinstance(saved, torch.Tensor) and saved.is_complex():
                state_dict[key] = torch.view_as_real(saved.resolve_conj())
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    @staticmethod
    def _complex(parts, dtype):
        real, imag = parts.to(dtype).unbind(dim=-1)
        # Coalesced replica views can have an odd storage offset.
        return torch.complex(real, imag)

    def forward(self, spectrum):
        dtype = spectrum.real.dtype
        return nn.functional.linear(spectrum, self._complex(self.weight, dtype),
                                    self._complex(self.bias, dtype))


class FrequencyEmbedding(nn.Module):
    def __init__(self, d_model, res_len, augmentation=("none",)):
        super().__init__()
        self.d_model = d_model
        self.embeddings = nn.ModuleList([
            _SpectralLinear(res // 2 + 1, d_model // 2 + 1)
            for res in res_len
        ])

        self.augmentation = nn.ModuleList(
            [get_augmentation(aug) for aug in augmentation]
        )

    def forward(self, x_list):
        x_out = []
        for l in range(len(x_list)):
            x = torch.fft.rfft(x_list[l], dim=-1)
            out = self.embeddings[l](x)
            out = torch.fft.irfft(out, dim=-1, n=self.d_model)

            if self.training:
                out = random.choice(self.augmentation)(out)
            x_out.append(out)

        return x_out
