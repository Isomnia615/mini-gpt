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

    def forward(self, x: torch.Tensor, past_kv=None, use_cache: bool = False):
        batch, block, d_model = x.shape

        # 1) 历史长度：past_kv 是上一轮存下的 (k, v)
        past = 0 if past_kv is None else past_kv[0].size(2)
        total = past + block
        if total > self.mask.size(0):
            raise AssertionError(
                f"past+new={total} 超过 attention block_size {self.mask.size(0)}"
            )

        q = self.query(x).view(batch, block, self.head, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch, block, self.head, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch, block, self.head, self.head_dim).transpose(1, 2)

        # 2) 位置必须从 past 开始（RoPE 用绝对位置）
        positions = torch.arange(past, total, device=x.device)
        q = apply_rope(q, positions)
        k = apply_rope(k, positions)

        # 3) 把新算的 k/v 接到历史后面
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v) if use_cache else None

        attn = (q @ k.transpose(-2, -1)) * self.scale
        # 4) 掩码按 query 行偏移：新 token 只能看 [0, total)
        attn = attn.masked_fill(~self.mask[past:total, :total], float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(batch, block, d_model)
        y = self.out(y)
        return self.resid_dropout(y), present
