"""最佳验证点 checkpoint 的保存与加载。"""

from dataclasses import fields
from pathlib import Path

import torch

from models.config import TrainConfig


def config_to_dict(config: TrainConfig) -> dict:
    if hasattr(config, "to_dict"):
        return config.to_dict()

    payload = dict(vars(config))
    if hasattr(config, "device"):
        payload["device"] = config.device
    return payload


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    config: TrainConfig,
    step: int,
    val_loss: float,
) -> None:
    """保存最佳验证点。path 通常就是 run_dir/best.pt。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model": model.state_dict(),
            "config": config_to_dict(config),
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict:
    obj = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(obj, dict) and "model" in obj:
        return obj

    return {
        "model": obj,
        "config": None,
        "step": None,
        "val_loss": None,
    }


def config_from_checkpoint(checkpoint: dict) -> TrainConfig:
    """从 checkpoint 恢复 TrainConfig；没有 config 时用默认值。"""
    payload = checkpoint.get("config")
    if not payload:
        return TrainConfig()

    if hasattr(TrainConfig, "from_dict"):
        return TrainConfig.from_dict(payload)

    known = {item.name for item in fields(TrainConfig)}
    config = TrainConfig(
        **{key: value for key, value in payload.items() if key in known}
    )
    for key in ("device", "seed", "data_dir", "tokenizer_path", "run_root", "num_workers"):
        if key in payload:
            setattr(config, key, payload[key])
    return config


def find_latest_checkpoint(run_root: str | Path = "runs") -> Path | None:
    """找 runs/*/best.pt 中最新修改的一个。"""
    run_root = Path(run_root)
    candidates = list(run_root.glob("*/best.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def resolve_checkpoint(
    path: str | Path | None,
    run_root: str | Path = "runs",
) -> Path:
    """--checkpoint 为空时找最新 best.pt，再回退到 gpt_model.pth。"""
    if path:
        candidate = Path(path)
        if not candidate.exists():
            raise FileNotFoundError(f"checkpoint 不存在：{candidate}")
        return candidate

    latest = find_latest_checkpoint(run_root)
    if latest is not None:
        return latest

    legacy = Path("gpt_model.pth")
    if legacy.exists():
        return legacy

    raise FileNotFoundError(
        "找不到 checkpoint：请用 --checkpoint 指定，或先训练生成 runs/*/best.pt"
    )
