"""ADformer classifier using the last token of each temporal and spatial scale."""
import torch
from torch import nn

from layers.ADformer_EncDec import Encoder, EncoderLayer
from layers.Embed import TokenChannelEmbedding
from layers.SelfAttention_Family import ADformerLayer


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.enc_in = configs.enc_in
        self.output_attention = configs.output_attention
        patch_lengths = [] if configs.no_temporal_block else list(map(int, configs.patch_len_list.split(",")))
        channel_dims = [] if configs.no_spatial_block else list(map(int, configs.up_dim_list.split(",")))
        if not (patch_lengths or channel_dims):
            raise ValueError("Enable at least one ADformer branch.")
        self.enc_embedding = TokenChannelEmbedding(
            self.enc_in, self.seq_len, configs.d_model, patch_lengths, channel_dims,
            patch_lengths, configs.dropout, configs.augmentations.split(","),
            positional_embedding=getattr(configs, "positional_embedding", "fixed"),
            channel_embedding=getattr(configs, "channel_embedding", "learnable"),
            spatial_patch_len=getattr(configs, "patch_len", 32),
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    ADformerLayer(
                        len(patch_lengths), len(channel_dims), configs.d_model, configs.n_heads,
                        configs.dropout, configs.output_attention, configs.no_inter_attn,
                    ),
                    configs.d_model, configs.d_ff, dropout=configs.dropout,
                    activation=getattr(configs, "activation", "gelu"),
                )
                for _ in range(configs.e_layers)
            ],
        )
        self.act = nn.GELU()
        self.dropout = nn.Dropout(configs.dropout)
        self.classifier = nn.Linear(configs.d_model * (len(patch_lengths) + len(channel_dims)), configs.num_class)

    def supervised(self, x_enc, x_mark_enc=None):
        temporal, spatial = self.enc_embedding(x_enc)
        temporal, spatial, _, _ = self.encoder(temporal, spatial)
        routers = torch.cat((temporal or []) + (spatial or []), dim=1)
        return self.classifier(self.dropout(self.act(routers)).flatten(1))

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.supervised(x_enc, x_mark_enc)
