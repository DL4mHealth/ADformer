"""Vanilla Transformer classifier for fixed-length EEG windows."""
from torch import nn
from torch.nn import functional as F

from layers.Embed import DataEmbedding
from layers.Transformer_EncDec import classification_encoder


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.enc_embedding = DataEmbedding(
            configs.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout,
        )
        self.encoder = classification_encoder(configs)
        self.dropout = nn.Dropout(configs.dropout)
        self.projection = nn.Linear(configs.d_model * configs.seq_len, configs.num_class)

    def supervised(self, x_enc, x_mark_enc=None):
        features, _ = self.encoder(self.enc_embedding(x_enc, None))
        return self.projection(self.dropout(F.gelu(features)).flatten(1))

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.supervised(x_enc, x_mark_enc)
