from torch import nn


class BranchUpdate(nn.Module):
    """Post-attention residual and feed-forward update shared across scales in one branch."""

    def __init__(self, d_model, d_ff, dropout, activation):
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.activation = nn.ReLU() if activation == "relu" else nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, tokens, attention):
        x = self.attention_norm(tokens + self.dropout(attention))
        y = self.dropout(self.activation(self.conv1(x.transpose(1, 2))))
        y = self.dropout(self.conv2(y).transpose(1, 2))
        return self.output_norm(x + y)


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout, activation="relu"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.temporal = BranchUpdate(d_model, d_ff, dropout, activation) if attention.intra_attentions_t else None
        self.spatial = BranchUpdate(d_model, d_ff, dropout, activation) if attention.intra_attentions_c else None

    def forward(self, x_t, x_c, attn_mask=None, tau=None, delta=None):
        update_t, update_c, attn_t, attn_c = self.attention(
            x_t, x_c, attn_mask=attn_mask, tau=tau, delta=delta
        )
        temporal = [self.temporal(tokens, update) for tokens, update in zip(x_t, update_t)]
        spatial = [self.spatial(tokens, update) for tokens, update in zip(x_c, update_c)]
        return temporal, spatial, attn_t, attn_c


class Encoder(nn.Module):
    def __init__(self, attn_layers):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)

    def forward(self, x_t, x_c, attn_mask=None, tau=None, delta=None):
        attns_t, attns_c = [], []
        for layer in self.attn_layers:
            x_t, x_c, attn_t, attn_c = layer(x_t, x_c, attn_mask=attn_mask, tau=tau, delta=delta)
            attns_t.append(attn_t)
            attns_c.append(attn_c)

        temporal = [tokens[:, -1:] for tokens in x_t] or None
        spatial = [tokens[:, -1:] for tokens in x_c] or None
        return temporal, spatial, attns_t, attns_c
