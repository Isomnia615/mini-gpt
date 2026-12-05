import torch
import torch.nn as nn


class Embedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, block_size: int, dropout: float):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model) # 构建词嵌入矩阵
        self.dropout = nn.Dropout(dropout)

        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        batch, seq_len = idx.shape
        if seq_len > self.block_size:
            raise AssertionError(
                f"输入序列长度 {seq_len} 超过 block_size {self.block_size}"
            )

        x = self.token_embedding(idx)
        return self.dropout(x)
