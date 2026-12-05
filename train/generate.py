from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from models.checkpoint import config_from_checkpoint, load_checkpoint
from models.config import TrainConfig
from models.forward import GPT
from tokenizer.bpe import BPETokenizer


def _resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return name


@torch.no_grad()
def generate(
    model,
    idx,
    max_new_tokens,
    block_size,
    temperature=0.75,
    top_k=None,
    top_p=0.95,
    repetition_penalty=1.35,
):
    model.eval()

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)

        # 取最后一个位置的预测分数
        logits = logits[:, -1, :]

        # 重复惩罚：已经出现过的 token 降低概率，减少车轱辘话
        if repetition_penalty != 1.0:
            for b in range(idx.size(0)):
                for token in set(idx[b].tolist()):
                    if logits[b, token] > 0:
                        logits[b, token] /= repetition_penalty
                    else:
                        logits[b, token] *= repetition_penalty

        # 温度调节
        logits = logits / temperature

        # top-k 截断
        if top_k is not None:
            k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, k)
            logits[logits < values[:, [-1]]] = float("-inf")

        probs = F.softmax(logits, dim=-1)

        # top-p（nucleus）截断
        if top_p is not None:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            remove = cumulative - sorted_probs > top_p
            sorted_probs[remove] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            next_token = torch.multinomial(sorted_probs, num_samples=1)
            next_token = sorted_idx.gather(-1, next_token)
        else:
            next_token = torch.multinomial(probs, num_samples=1)

        # 拼接到原序列
        idx = torch.cat((idx, next_token), dim=1)

    return idx


def _build_model(config, checkpoint):
    config.device = _resolve_device(config.device)
    model = GPT(
        config.vocab_size,
        config.block_size,
        config.d_model,
        config.head,
        config.layers,
        dropout=config.dropout,
    ).to(config.device)
    model.load_state_dict(checkpoint["model"])
    return model


def load_model():
    tokenizer = BPETokenizer.load(PROJECT_ROOT / "tokenizer.json")
    best_path = PROJECT_ROOT / "checkpoints" / "best.pt"
    legacy_path = PROJECT_ROOT / "gpt_model.pth"

    if best_path.exists():
        try:
            checkpoint = load_checkpoint(best_path, map_location="cpu")
            config = config_from_checkpoint(checkpoint)
            if config.vocab_size != tokenizer.vocab_size:
                raise ValueError(
                    f"best.pt 的 vocab_size={config.vocab_size} 与 "
                    f"tokenizer 的 vocab_size={tokenizer.vocab_size} 不一致"
                )
            model = _build_model(config, checkpoint)
            print(f"checkpoint: {best_path}")
            return tokenizer, config, model
        except Exception as exc:
            print(f"best.pt 不可用，回退到 gpt_model.pth：{exc}")

    if not legacy_path.exists():
        raise FileNotFoundError("checkpoints/best.pt 和 gpt_model.pth 都不存在")

    checkpoint = load_checkpoint(legacy_path, map_location="cpu")
    config = TrainConfig()
    config.vocab_size = tokenizer.vocab_size
    model = _build_model(config, checkpoint)
    print(f"checkpoint: {legacy_path}")
    return tokenizer, config, model


def main():
    tokenizer, config, model = load_model()

    prompt = input("请输入提示文本：")
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("提示文本不能为空。")

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=config.device)
    output_ids = generate(
        model,
        idx,
        max_new_tokens=150,
        block_size=config.block_size,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.2,
    )[0].tolist()
    print(tokenizer.decode(output_ids))


if __name__ == "__main__":
    main()
