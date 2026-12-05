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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
