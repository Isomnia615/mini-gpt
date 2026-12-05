"""实验一：固定计算量下，batch size × sequence length 对训练速度/显存的影响。

用法（项目根目录）：python bench/train_bs_seq.py
输出：results/train_bs_seq_v3.jsonl
"""
import json
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.forward import GPT  # noqa: E402

VOCAB, DEV, BLOCK = 7756, "cuda", 512
GRID = [
    (64, 128), (128, 128), (256, 128),
    (32, 256), (64, 256), (128, 256),
    (16, 512), (32, 512), (64, 512),
]
WARMUP, K_STEPS, REPEATS = 3, 10, 5


def dev_us(e):
    return getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))


def event_ms(step):
    """连续 K 步再算平均，返回中位数（毫秒/步）。"""
    per = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(K_STEPS):
            step()
        e.record()
        torch.cuda.synchronize()
        per.append(s.elapsed_time(e) / K_STEPS)
    per.sort()
    return per[len(per) // 2]


def gpu_ms_of(step):
    """只用 CUDA 活动统计 kernel 时间，避免算子行与 kernel 行重复计数。"""
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(K_STEPS):
            step()
        torch.cuda.synchronize()
    return sum(dev_us(x) for x in prof.key_averages()) / K_STEPS / 1e3


def main():
    Path("results").mkdir(exist_ok=True)
    model = GPT(VOCAB, BLOCK, 128, 4, 4, dropout=0.1).to(DEV)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,}  最大序列: {BLOCK}")

    out = Path("results/train_bs_seq_v3.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for bs, seq in GRID:
            x = torch.randint(0, VOCAB, (bs, seq), device=DEV)
            y = torch.randint(0, VOCAB, (bs, seq), device=DEV)

            def step():
                opt.zero_grad(set_to_none=True)
                _, loss = model(x, y)
                loss.backward()
                opt.step()

            row = {"exp": "train_bs_seq_v3", "bs": bs, "seq": seq, "tokens": bs * seq}
            try:
                for _ in range(WARMUP):
                    step()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                ms = event_ms(step)
                gpu_ms = gpu_ms_of(step)
                peak = torch.cuda.max_memory_allocated() / 2**20
                row.update(
                    status="ok",
                    ms_step=round(ms, 3),
                    cpu_ms=round(max(ms - gpu_ms, 0), 3),
                    gpu_ms=round(gpu_ms, 3),
                    gpu_ratio=round(gpu_ms / ms, 3),
                    tokens_per_s=round(bs * seq / (ms / 1e3), 1),
                    gpu_tflops=round(6 * n_params * bs * seq / (gpu_ms / 1e3) / 1e12, 2),
                    peak_mb=round(peak, 1),
                    mb_per_token=round(peak * 2**20 / (bs * seq) / 2**20, 4),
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

    print(f"\n完成：{out}")


if __name__ == "__main__":
    main()