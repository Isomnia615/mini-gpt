from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from models.train import train
from data.prepare_data import main as prepare_data
from data.dataset import TokDataset
from models.config import TrainConfig
import numpy as np
from models.forward import GPT
from tokenizer.bpe import BPETokenizer
from train.scheduler import get_scheduler

torch.manual_seed(42)
np.random.seed(42)

data_dir = PROJECT_ROOT / "data"
required_files = [
    data_dir / "train_data.npy",
    data_dir / "val_data.npy",
    data_dir / "meta.json",
    PROJECT_ROOT / "tokenizer.json",
]

if not all(path.exists() for path in required_files):
    print("数据文件不完整，调用 prepare_data() 生成……")
    prepare_data()
else:
    print("检测到已有数据，直接使用；如需重建请手动运行 python data/prepare_data.py")

config = TrainConfig()
config.vocab_size = json.loads(
    (data_dir / "meta.json").read_text(encoding="utf-8")
)["vocab_size"]

tokenizer = BPETokenizer.load(PROJECT_ROOT / "tokenizer.json")
if tokenizer.vocab_size != config.vocab_size:
    raise ValueError(
        f"tokenizer.vocab_size={tokenizer.vocab_size} 与 "
        f"meta.vocab_size={config.vocab_size} 不一致；"
        "请备份后重新运行 python data/prepare_data.py"
    )

model = GPT(
    vocab_size=config.vocab_size,
    block_size=config.block_size,
    d_model=config.d_model,
    head=config.head,
    layers=config.layers,
    dropout=config.dropout,
).to(config.device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config.learning_rate,
    weight_decay=config.weight_decay,
    betas=(0.9, 0.95),
)

scheduler = get_scheduler(
    optimizer,
    config.warmup_steps,
    config.max_iters,
    config.min_lr,
    config.learning_rate,
)

train_data = torch.from_numpy(np.load(data_dir / "train_data.npy")).long()
val_data = torch.from_numpy(np.load(data_dir / "val_data.npy")).long()

train_loader = torch.utils.data.DataLoader(
    TokDataset(train_data, config.block_size),
    batch_size=config.batch_size,
    shuffle=True
)

val_loader = torch.utils.data.DataLoader(
    TokDataset(val_data, config.block_size),
    batch_size=config.batch_size,
    shuffle=False
)

train(
    model,
    optimizer,
    scheduler,
    train_loader,
    val_loader,
    config=config,
)
