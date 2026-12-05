from __future__ import annotations

from dataclasses import dataclass, field
import torch

@dataclass
class TrainConfig:
    # 数据相关（实际训练前会由 meta.json / tokenizer 覆盖）
    vocab_size: int = 0
    batch_size: int = 24
    block_size: int = 256
    dropout: float = 0.1

    # 模型相关
    d_model: int = 192
    head: int = 6
    layers: int = 6
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 训练相关
    warmup_steps: int = 1000
    max_iters: int = 23000
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    min_lr: float = 5e-5

    # 验证
    eval_interval: int = 250