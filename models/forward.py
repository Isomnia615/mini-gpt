import torch
import torch.nn as nn
import torch.nn.functional as F

from .TransformerBlock import TransformerBlock
from .embedding import Embedding


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        d_model: int,
        head: int,
        layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model

        self.embedding = Embedding(vocab_size, d_model, block_size, dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, head, block_size, dropout)
                for _ in range(layers)
            ]
        ) # 四个网络层
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # weight tying：输出层和 token embedding 共享参数
        self.lm_head.weight = self.embedding.token_embedding.weight

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x) # 最后的 layer norm
        logits = self.lm_head(x) # 得到预测分数

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)
