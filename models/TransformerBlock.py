import torch
import torch.nn as nn

from .FFN import FFN
from .attention import MultiHeadAttention


class TransformerBlock(nn.Module):

    def __init__(
        self,
        d_model: int,
        head: int,
        block_size: int,
        dropout: float,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, head, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, dropout)

    def forward(self, x: torch.Tensor, past_kv=None, use_cache: bool = False):
        attn_out, present = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, present
