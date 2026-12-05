"""实验二：KV Cache 对生成速度的影响。

用法（项目根目录）：python bench/kv_cache.py
输出：results/kv_cache.jsonl
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.forward import GPT  # noqa: E402

VOCAB, DEV, BLOCK = 13707, "cuda", 1024
CONFIGS = [  # (prompt_len, gen_len, batch)
    (32, 64, 1), (32, 128, 1), (128, 64, 1), (128, 128, 1),
    (32, 64, 16), (32, 128, 16), (128, 64, 16), (128, 128, 16),
    # gen 继续拉长（bs=16），画 scaling 曲线
    (128,256,16),(128,512,16),
    # bs=1 的长 gen 对照：验证“小 batch 下 cache 不划算”
    (128,256,1),(128,512,1)
]


def dev_us(e):
    return getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))


@torch.no_grad()
def gen_nocache(model, idx, n, block):
    """不用缓存：每步都把前缀整个重算一遍。"""
    model.eval()
    for _ in range(n):
        logits, _ = model(idx[:, -block:])
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


@torch.no_grad()
def gen_cache(model, idx, n, block):
    """用缓存：只算新 token，历史 K/V 从 past 里取。"""
    model.eval()
    past = None
    for step in range(n):
        cur = idx if step == 0 else idx[:, -1:]      # 第一步 prefill 整段
        logits, _, past = model(cur, past_kv=past, use_cache=True)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


@torch.no_grad()
def verify(model, idx, atol=1e-4):
    """逐位置比对 logits：有/无 cache 必须数值一致。"""
    full, _ = model(idx)

    pre, _, _ = model(idx, use_cache=True)                   # prefill 路径
    torch.testing.assert_close(pre, full, atol=atol, rtol=atol)

    past = None
    for t in range(idx.size(1)):                             # 逐 token 路径
        lg, _, past = model(idx[:, t:t + 1], past_kv=past, use_cache=True)
        torch.testing.assert_close(lg[:, -1], full[:, t], atol=atol, rtol=atol)


def run(fn):
    """返回 (墙钟秒, GPU 毫秒, 峰值 MB)。两次独立跑，避免 profiler 干扰墙钟。"""
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    gpu_ms = sum(dev_us(e) for e in prof.key_averages()) / 1e3
    return wall, gpu_ms, peak


def main():
    Path("results").mkdir(exist_ok=True)
    model = GPT(VOCAB, BLOCK, 192, 6, 6, dropout=0.0).to(DEV)
    model.eval()

    torch.manual_seed(0)
    verify(model, torch.randint(0, VOCAB, (2, 32), device=DEV))
    print("✓ 数值一致性校验通过（prefill 与逐 token 两条路径都比对过）\n")

    out = Path("results/kv_cache_v1.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for prompt, gen, bs in CONFIGS:
            torch.manual_seed(0)
            idx0 = torch.randint(0, VOCAB, (bs, prompt), device=DEV)

            w_no, g_no, m_no = run(lambda: gen_nocache(model, idx0, gen, BLOCK))
            w_c, g_c, m_c = run(lambda: gen_cache(model, idx0, gen, BLOCK))

            row = {
                "exp": "kv_cache", "prompt": prompt, "gen": gen, "bs": bs,
                "wall_no_cache_s": round(w_no, 3),
                "wall_cache_s": round(w_c, 3),
                "speedup_wall": round(w_no / w_c, 2),
                "gpu_ms_no_cache": round(g_no, 1),
                "gpu_ms_cache": round(g_c, 1),
                "speedup_gpu": round(g_no / max(g_c, 1e-6), 1),
                "peak_mb_no_cache": round(m_no, 1),
                "peak_mb_cache": round(m_c, 1),
                "tokens_per_s_cache": round(bs * gen / w_c, 1),
            }
            print(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    print(f"\n完成：{out}")


if __name__ == "__main__":
    main()