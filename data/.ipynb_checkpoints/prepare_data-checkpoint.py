from pathlib import Path
import argparse
import json
import re
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from tokenizer.bpe import BPETokenizer
from models.config import TrainConfig

NUM_MERGES = 1200


def split_train_val(
    data: torch.Tensor,
    block_size: int,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 block_size 分块后随机划分训练/验证集。
    """
    n_blocks = len(data) // block_size
    if n_blocks < 2:
        split = int((1 - val_ratio) * len(data))
        return data[:split], data[split:]

    blocks = data[: n_blocks * block_size].reshape(n_blocks, block_size)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_blocks)
    n_val = max(1, int(round(val_ratio * n_blocks)))
    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])

    train_parts = [blocks[i] for i in train_idx]
    tail = data[n_blocks * block_size :]
    if tail.numel():
        train_parts.append(tail)

    train_data = torch.cat(train_parts)
    val_data = torch.cat([blocks[i] for i in val_idx])
    return train_data, val_data


def process(text: str) -> str:
    """保留 corpus.txt 原有的换行/空行，只压缩行内空格和制表符。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip() + "\n"


def main(merges: int = NUM_MERGES) -> None:
    text = (DATA_DIR / "corpus.txt").read_text(encoding="utf-8")
    text = process(text)

    (DATA_DIR / "corpus_clean.txt").write_text(
        text, encoding="utf-8", newline="\n"
    )

    print(f"语料字符数：{len(text):,}")

    tokenizer = BPETokenizer()
    ids = tokenizer.train(text, num_merges=merges)
    tokenizer.save(PROJECT_ROOT / "tokenizer.json")

    data = torch.tensor(ids, dtype=torch.long)
    block_size = TrainConfig(vocab_size=tokenizer.vocab_size).block_size
    train_data, val_data = split_train_val(data, block_size)

    print(f"训练 token 数：{len(train_data):,}")
    print(f"验证 token 数：{len(val_data):,}")
    print(f"压缩率：{len(text) / len(ids):.3f} 字/token")

    np.save(DATA_DIR / "train_data.npy", train_data.numpy())
    np.save(DATA_DIR / "val_data.npy", val_data.numpy())

    meta = {
        "vocab_size": tokenizer.vocab_size,
        "num_tokens": len(ids),
        "num_merges": len(tokenizer.merges),
    }
    (DATA_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"vocab_size：{tokenizer.vocab_size:,}（字符 {len(tokenizer.chars):,} + unk + merges {len(tokenizer.merges)}）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="重建语料、tokenizer 与训练数据")
    parser.add_argument("--merges", type=int, default=NUM_MERGES, help="BPE 合并步数")
    args = parser.parse_args()
    main(merges=args.merges)
