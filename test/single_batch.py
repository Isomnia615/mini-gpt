"""测试单个 batch 能否被过拟合。"""

from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from data.dataset import TokDataset
from models.config import TrainConfig
from models.forward import GPT


def overfit_one_batch(model, optimizer, fixed_x, fixed_y, grad_clip, steps=1000):
    model.train()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(fixed_x, fixed_y)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        if step % 50 == 0:
            print(
                f"step: {step}, loss: {loss.item():.4f}, "
                f"grad_norm: {grad_norm.item():.4f}"
            )


def main():
    config = TrainConfig()
    meta = json.loads(
        (PROJECT_ROOT / "data" / "meta.json").read_text(encoding="utf-8")
    )
    config.vocab_size = int(meta["vocab_size"])
    device = config.device

    train_data = torch.from_numpy(np.load("data/train_data.npy")).long()
    train_loader = torch.utils.data.DataLoader(
        TokDataset(train_data, config.block_size),
        batch_size=config.batch_size,
        shuffle=True,
    )
    fixed_x, fixed_y = next(iter(train_loader))
    fixed_x = fixed_x.to(device)
    fixed_y = fixed_y.to(device)

    print("x shape:", fixed_x.shape)
    print("y shape:", fixed_y.shape)

    model = GPT(
        vocab_size=config.vocab_size,
        block_size=config.block_size,
        d_model=config.d_model,
        head=config.head,
        layers=config.layers,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.0,
    )
    overfit_one_batch(
        model,
        optimizer,
        fixed_x,
        fixed_y,
        grad_clip=config.grad_clip,
        steps=1000,
    )


if __name__ == "__main__":
    main()
