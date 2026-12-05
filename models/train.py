import csv
import time
from pathlib import Path

import torch

from .checkpoint import save_checkpoint
from .config import TrainConfig


@torch.no_grad()
def evaluate_loss(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    count = 0

    for x, y in val_loader:
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        count += 1

    model.train()
    if count == 0:
        raise ValueError("验证集为空，无法评估")
    return total_loss / count


def train(
    model,
    optimizer,
    scheduler,
    train_loader,
    val_loader,
    config=None,
    log_dir="logs",
    checkpoint_dir="checkpoints",
):
    
    """训练循环：记录 train loss，验证时保存 best checkpoint。"""
    config = config or TrainConfig()
    device = torch.device(config.device)
    log_dir = Path(log_dir)
    checkpoint_dir = Path(checkpoint_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / "best.pt"
    best_val = float("inf")
    best_step = 0
    step = 0

    model.train()

    with open(log_dir / "train.csv", "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["step", "loss", "learning_rate", "grad_norm"])

        while step < config.max_iters:
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)

                optimizer.zero_grad(set_to_none=True)
                _, loss = model(x, y)
                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.grad_clip
                )

                optimizer.step()
                scheduler.step()
                step += 1

                writer.writerow(
                    [
                        step,
                        loss.item(),
                        optimizer.param_groups[0]["lr"],
                        grad_norm.item(),
                    ]
                )

                if step % 100 == 0:
                    print(
                        f"step: {step}, "
                        f"train_loss: {loss.item():.4f}"
                    )

                if step % config.eval_interval == 0 or step >= config.max_iters:
                    val_loss = evaluate_loss(model, val_loader, device)
                    print(
                        f"step: {step}, "
                        f"val_loss: {val_loss:.4f}"
                    )

                    if val_loss < best_val:
                        best_val = val_loss
                        best_step = step
                        save_checkpoint(
                            best_path,
                            model,
                            config,
                            step=step,
                            val_loss=val_loss,
                        )
                        print(f"保存最佳验证点：{best_path} (val_loss={val_loss:.4f})")

                    model.train()

                log_file.flush()

                if step >= config.max_iters:
                    break

    torch.save(model.state_dict(), "gpt_model.pth")

    return {
        "best_val": best_val,
        "best_step": best_step,
        "best_path": str(best_path) if best_path.exists() else None,
        "steps": step,
    }


def measure_performance(
    model,
    optimizer,
    scheduler,
    train_loader,
    device,
    warmup_steps,
    measure_steps,
):
    """用 DataLoader 直接测吞吐量。"""
    model.train()
    device = torch.device(device)
    data_iter = iter(train_loader)

    def next_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup_steps):
        x, y = next_batch()
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    tokens = 0
    for _ in range(measure_steps):
        x, y = next_batch()
        x, y = x.to(device), y.to(device)
        tokens += x.numel()

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start
    tokens_per_sec = tokens / elapsed

    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Tokens/s: {tokens_per_sec:.2f}")

    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated(device)
        print(f"GPU Peak Memory: {peak_mem / 1024**2:.2f} MB")

    return tokens_per_sec
