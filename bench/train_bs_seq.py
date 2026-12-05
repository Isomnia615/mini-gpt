"""
实验一：batch size × sequence length 对训练速度/显存的影响。

用法（项目根目录）：python bench/train_bs_seq.py
结果写入 results/train_bs_seq.jsonl
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.forward import GPT 

VOCAB = 7756          # 和 tokenizer.json 一致
DEVICE = "cuda"
SEQ_LIST = (32, 64, 128)                      # 序列长度
BS_LIST = (1, 2, 4, 8, 16, 32, 64)            # batch size
WARMUP, ITERS = 3, 10                         # 热身3次，正式测10次
K_STEPS = 10     # 一次连续跑 10 步
REPEATS = 5      # 重复 5 组取中位数


def measure_block(fn,k_steps=K_STEPS, repeats=REPEATS):
    """返回每步耗时（毫秒）的中位数。整块只同步一次，把固定开销摊掉。"""
    per_step = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(k_steps):
            fn()
        end.record()
        torch.cuda.synchronize()
        per_step.append(start.elapsed_time(end) / k_steps)   # ms/步
    per_step.sort()
    return per_step[len(per_step) // 2]


def main():
    Path("results").mkdir(exist_ok=True)

    # 模型只建一次：架构固定，只改输入形状
    model = GPT(VOCAB, 128, 128, 4, 4, dropout=0.1).to(DEVICE)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)

    with open("results/train_bs_seq.jsonl", "w", encoding="utf-8") as f:
        for seq in SEQ_LIST:
            for bs in BS_LIST:
                x = torch.randint(0, VOCAB, (bs, seq), device=DEVICE)
                y = torch.randint(0, VOCAB, (bs, seq), device=DEVICE)
                # 随机造指定规格的token用来测速度

                def step():
                    opt.zero_grad(set_to_none=True)
                    _, loss = model(x, y)
                    loss.backward()
                    opt.step()

                row = {"exp": "train_bs_seq", "bs": bs, "seq": seq}
                try:
                    for _ in range(WARMUP):
                        step()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    # 预热，建cuda上下文，编译kernels，清空显存峰值统计，否则第一次正式跑慢很多倍

                    ms = measure_block(step)
                    med = ms / 1e3
                    row.update(
                        status="ok",
                        ms_median=round(ms, 3),
                        tokens_per_s=round(bs * seq / med, 1),
                        peak_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                        reserved_mb=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                    )
                except RuntimeError as e:
                    if "out of memory" not in str(e):
                        raise
                    row["status"] = "oom"
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()

                print(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                del x, y, step

                if row["status"] == "oom":
                    print(f"  ↳ seq={seq} 在 bs={bs} 显存不足，更大的 bs 跳过")
                    break

    print("\n完成：results/train_bs_seq.jsonl")


if __name__ == "__main__":
    main()