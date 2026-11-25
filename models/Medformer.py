"""Temporal-only Medformer used in the original ADformer baseline experiments."""
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from layers.Augmentation import ChannelMask, Shuffle, TemporalMask, get_augmentation
from layers.Embed import CrossChannelTokenEmbedding, PositionalEmbedding
from layers.MedGNN_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import ADformerLayer


class TemporalEmbedding(nn.Module):
    def __init__(self, configs, patches):
        super().__init__()
        self.value_embeddings_t = nn.ModuleList(
            CrossChannelTokenEmbedding(configs.enc_in, patch, configs.d_model) for patch in patches
        )
        self.paddings = nn.ModuleList(nn.ReplicationPad1d((0, patch)) for patch in patches)
        self.position_embedding_t = PositionalEmbedding(configs.d_model)
        # Original temporal-only checkpoints include this inactive positional buffer.
        self.position_embedding_c = PositionalEmbedding(configs.seq_len)
        self.augmentation = nn.ModuleList(get_augmentation(name) for name in configs.augmentations.split(","))
        self.learnable_embeddings_t = nn.ParameterList(
            nn.Parameter(torch.randn(1, configs.d_model)) for _ in patches
        )

    def _augment(self, x):
        transform = random.choice(self.augmentation)
        # The original mask/shuffle implementations drew index permutations on CPU.
        if self.training and isinstance(transform, (TemporalMask, ChannelMask)):
            dim = -1 if isinstance(transform, TemporalMask) else 1
            length = x.size(dim)
            indices = torch.randperm(length)[:int(length * transform.ratio)].to(x.device)
            return x.index_fill(dim, indices, 0)
        if self.training and isinstance(transform, Shuffle):
            if torch.rand(1) < transform.prob:
                return x[:, torch.randperm(x.size(1)), :]
            return x
        return transform(x)

    def forward(self, x):
        channels = x.transpose(1, 2)
        scales = []
        for padding, embed, bias in zip(self.paddings, self.value_embeddings_t, self.learnable_embeddings_t):
            patches = padding(self._augment(channels)).unsqueeze(1)
            tokens = embed(patches).squeeze(2).transpose(1, 2)
            scales.append(tokens + bias + self.position_embedding_t(tokens))
        return scales


class TemporalAttention(ADformerLayer):
    def __init__(self, configs, num_scales):
        super().__init__(num_scales, 0, configs.d_model, configs.n_heads, configs.dropout,
                         configs.output_attention, configs.no_inter_attn)
        # Use the original explicit scaled softmax and its attention-dropout path.
        layers = list(self.intra_attentions_t)
        if self.inter_attention_t is not None:
            layers.append(self.inter_attention_t)
        for layer in layers:
            layer.inner_attention.scale = 1 / math.sqrt(configs.d_model // configs.n_heads)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        return self._branch(x, self.intra_attentions_t, self.inter_attention_t, tau, delta)


class TemporalEncoderLayer(EncoderLayer):
    def __init__(self, configs, num_scales):
        dim = configs.d_model
        hidden = configs.d_ff or 4 * dim
        super().__init__(TemporalAttention(configs, num_scales), dim, hidden, configs.dropout, configs.activation)
        # Preserve the original initialization sequence and strict checkpoint layout.
        self.conv3 = nn.Conv1d(dim, hidden, 1)
        self.conv4 = nn.Conv1d(hidden, dim, 1)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        patches = list(map(int, configs.patch_len_list.split(",")))
        self.enc_embedding = TemporalEmbedding(configs, patches)
        self.encoder = Encoder(
            [TemporalEncoderLayer(configs, len(patches)) for _ in range(configs.e_layers)],
            norm_layer=nn.LayerNorm(configs.d_model),
        )
        self.dropout = nn.Dropout(configs.dropout)
        self.classifier = nn.Linear(len(patches) * configs.d_model, configs.num_class)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        scales, _ = self.encoder(self.enc_embedding(x_enc))
        routers = torch.stack([tokens[:, -1] for tokens in scales], dim=1)
        return self.classifier(self.dropout(F.gelu(routers)).flatten(1))
