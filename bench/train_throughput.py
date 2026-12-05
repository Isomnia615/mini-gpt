import json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data.dataset import TokDataset
from models.config import TrainConfig
from models.forward import GPT

BS = 24          # 和 bench 的 (64,128) 对齐
WARM, STEPS = 20, 200

meta = json.loads((ROOT / "data/meta.json").read_text(encoding="utf-8"))
config = TrainConfig(vocab_size=meta["vocab_size"])
device = torch.device(config.device)

model = GPT(config.vocab_size, config.block_size, config.d_model, config.head,
            config.layers, config.dropout).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=5e-4)

data = torch.from_numpy(np.load(ROOT / "data/train_data.npy")).long()
loader = torch.utils.data.DataLoader(
    TokDataset(data, config.block_size), batch_size=BS, shuffle=True, num_workers=0
)
it = iter(loader)
model.train()

def step():
    x, y = next(it)                      # ← DataLoader 的真实开销在这里
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    opt.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
    opt.step()

for _ in range(WARM):
    step()
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(STEPS):
    step()
torch.cuda.synchronize()

dt = time.perf_counter() - t0
tok = STEPS * BS * config.block_size
print(f"{tok/dt:,.0f} tokens/s   {dt/STEPS*1e3:.2f} ms/step   (bs={BS}, seq={config.block_size})")

# 207,652 tokens/s   78.90 ms/step   (bs=64, seq=256)
# 152,063 tokens/s   40.40 ms/step   (bs=24, seq=256)