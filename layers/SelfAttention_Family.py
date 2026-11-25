"""Attention modules shared by the EEG encoders."""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1,
                 output_attention=False):
        super().__init__()
        self.mask_flag = mask_flag
        self.scale = scale
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        # [batch, time, heads, dim] -> [batch, heads, time, dim]
        q, k, v = (x.transpose(1, 2) for x in (queries, keys, values))
        blocked = attn_mask.mask if self.mask_flag and attn_mask is not None else None
        causal = self.mask_flag and blocked is None
        if not self.output_attention and self.scale is None and hasattr(F, "scaled_dot_product_attention"):
            # The fused API uses True for positions that are allowed to attend.
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None if blocked is None else ~blocked,
                dropout_p=self.dropout.p if self.training else 0.0, is_causal=causal,
            )
            return output.transpose(1, 2).contiguous(), None

        scale = self.scale if self.scale is not None else 1 / sqrt(q.shape[-1])
        scores = (q @ k.transpose(-2, -1)) * scale
        if causal:
            blocked = torch.ones(q.shape[-2], k.shape[-2], device=q.device, dtype=torch.bool).triu(1)
        if blocked is not None:
            scores = scores.masked_fill(blocked, float("-inf"))
        weights = self.dropout(scores.softmax(dim=-1))
        output = (weights @ v).transpose(1, 2).contiguous()
        return output, weights if self.output_attention else None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        q = self.query_projection(queries).unflatten(-1, (self.n_heads, -1))
        k = self.key_projection(keys).unflatten(-1, (self.n_heads, -1))
        v = self.value_projection(values).unflatten(-1, (self.n_heads, -1))
        out, weights = self.inner_attention(q, k, v, attn_mask, tau=tau, delta=delta)
        return self.out_projection(out.flatten(2)), weights


def self_attention(d_model, n_heads, dropout, output_attention):
    return AttentionLayer(
        FullAttention(False, attention_dropout=dropout, output_attention=output_attention),
        d_model, n_heads,
    )


class ADformerLayer(nn.Module):
    def __init__(self, num_blocks_t, num_blocks_c, d_model, n_heads, dropout=0.1,
                 output_attention=False, no_inter=False):
        super().__init__()
        args = (d_model, n_heads, dropout, output_attention)
        self.intra_attentions_t = nn.ModuleList(self_attention(*args) for _ in range(num_blocks_t))
        self.intra_attentions_c = nn.ModuleList(self_attention(*args) for _ in range(num_blocks_c))
        self.inter_attention_t = self_attention(*args) if num_blocks_t > 1 and not no_inter else None
        self.inter_attention_c = self_attention(*args) if num_blocks_c > 1 and not no_inter else None

    @staticmethod
    def _branch(tokens, intra_attention, inter_attention, tau, delta):
        outputs, weights = [], []
        for values, layer in zip(tokens, intra_attention):
            output, attention = layer(values, values, values, tau=tau, delta=delta)
            outputs.append(output)
            weights.append(attention)

        if inter_attention is not None:
            routers = torch.cat([x[:, -1:] for x in outputs], dim=1)
            routers, attention = inter_attention(routers, routers, routers, tau=tau, delta=delta)
            outputs = [
                torch.cat((x[:, :-1], routers[:, i:i + 1]), dim=1)
                for i, x in enumerate(outputs)
            ]
            weights.append(attention)
        return outputs, weights

    def forward(self, x_t, x_c, attn_mask=None, tau=None, delta=None):
        time, attn_t = self._branch(x_t, self.intra_attentions_t, self.inter_attention_t, tau, delta)
        channel, attn_c = self._branch(x_c, self.intra_attentions_c, self.inter_attention_c, tau, delta)
        return time, channel, attn_t, attn_c


class FormerLayer(nn.Module):
    def __init__(self, num_blocks, d_model, n_heads, dropout=0.1, output_attention=False):
        super().__init__()
        self.intra_attentions = nn.ModuleList(
            self_attention(d_model, n_heads, dropout, output_attention) for _ in range(num_blocks)
        )

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        outputs, weights = [], []
        for i, (tokens, attention) in enumerate(zip(x, self.intra_attentions)):
            mask = None if attn_mask is None else attn_mask[i]
            output, weight = attention(tokens, tokens, tokens, attn_mask=mask, tau=tau, delta=delta)
            outputs.append(output)
            weights.append(weight)
        return outputs, weights


# MedGNN uses the same attention equation and parameter layout on its difference features.
DifferenceAttention = FullAttention
DifferenceAttentionLayer = AttentionLayer


class DifferenceFormerlayer(FormerLayer):
    def __init__(self, enc_in, num_blocks, d_model, n_heads, dropout=0.1, output_attention=False):
        super().__init__(num_blocks, d_model, n_heads, dropout, output_attention)
