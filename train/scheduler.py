#Warmup+Cosine

import math
from torch.optim.lr_scheduler import LambdaLR


def get_scheduler(
    optimizer,
    warmup_steps,
    max_steps,
    min_lr=3e-5,
    max_lr=3e-4,
):
    min_ratio = min_lr / max_lr

    def lr_lambda(step):

        # Warmup 阶段
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        # Cosine 衰减阶段
        progress = (step - warmup_steps) / (
            max_steps - warmup_steps
        )

        progress = min(progress, 1.0)

        cosine= 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)