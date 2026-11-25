"""EEG-Conformer with the project's ShallowNet stem and flattened classifier."""
from torch import nn
from torch.nn import functional as F

from layers.Embed import ShallowNetEmbedding
from layers.Transformer_EncDec import classification_encoder


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        if configs.seq_len < 28:
            raise ValueError("EEGConformer requires at least 28 time samples per window.")
        self.enc_embedding = ShallowNetEmbedding(configs.enc_in, configs.d_model, configs.dropout)
        self.encoder = classification_encoder(configs)
        self.dropout = nn.Dropout(configs.dropout)
        # 25-sample convolution, then width-4 average pooling with stride 2.
        tokens = 1 + (configs.seq_len - 28) // 2
        self.projection = nn.Linear(configs.d_model * tokens, configs.num_class)

    def supervised(self, x_enc, x_mark_enc=None):
        features, _ = self.encoder(self.enc_embedding(x_enc))
        return self.projection(self.dropout(F.gelu(features)).flatten(1))

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.supervised(x_enc, x_mark_enc)
