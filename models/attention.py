import torch
import torch.nn as nn

from .RoPE import apply_rope


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        head: int,
        block_size: int,
        dropout: float,
    ):
        super().__init__()

        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

        self.head = head
        self.head_dim = d_model // head
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, block, d_model = x.shape
        if block > self.mask.size(0):
            raise AssertionError(
                f"输入序列长度 {block} 超过 attention block_size {self.mask.size(0)}"
            )

        q = self.query(x).view(batch, block, self.head, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch, block, self.head, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch, block, self.head, self.head_dim).transpose(1, 2)

        positions = torch.arange(block, device=x.device)
        q = apply_rope(q, positions)
        k = apply_rope(k, positions)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(~self.mask[:block, :block], float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(batch, block, d_model)
        y = self.out(y)
        return self.resid_dropout(y)
