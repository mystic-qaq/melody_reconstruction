"""Train the clean-token denoiser. This is the only entry point that updates model weights."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from diffusion import EMA, build_model, clean_token_loss, make_train_pair, select_device, transpose_batch
from melody import DATA_DIR, SCHEMA, load_corpus


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def learning_rate(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


@torch.inference_mode()
def validate(model, clean, noisy, time, batch_size):
    model.eval()
    total = 0.0
    for begin in range(0, len(clean), batch_size):
        interval = slice(begin, begin + batch_size)
        logits = model(noisy[interval], time[interval])
        total += clean_token_loss(logits, clean[interval]).item() * len(clean[interval])
    return total / len(clean)


def training_mask(metadata: dict, arrays: dict, train_mask, volumes: str) -> torch.Tensor | None:
    if volumes == "all":
        return None
    wanted = {name.strip() for name in volumes.split(",") if name.strip()}
    by_song = [row["volume"] for row in metadata["songs"]]
    volume_of_window = [by_song[index] for index in arrays["song"]]
    keep = np.array([any(volume.startswith(name) for name in wanted) for volume in volume_of_window])
    return torch.as_tensor(keep[train_mask])


def train(args) -> None:
    if args.epochs < 1 or args.batch_size < 1 or not (0 < args.lr < math.inf) or not 0 <= args.seed < 2**32:
        raise ValueError("epochs, batch size and learning rate must be positive; seed must fit uint32.")
    metadata, arrays = load_corpus(args.data)
    device = select_device(args.device)
    torch.set_float32_matmul_precision("high")
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.manual_seed(args.seed)
    clean = torch.as_tensor(arrays["tokens"], dtype=torch.long, device=device)
    split = torch.as_tensor(arrays["split"], device=device)

    subset = training_mask(metadata, arrays, arrays["split"] == 0, args.train_volumes)
    train_set = clean[split == 0]
    if subset is not None:
        train_set = train_set[subset.to(device)]
    valid_set = clean[split == 1].repeat((2, 1, 1))
    valid_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    valid_noisy, valid_time = make_train_pair(valid_set, valid_rng)

    arch = {"width": args.width, "depth": args.depth, "heads": args.heads, "dropout": args.dropout}
    model = build_model(arch, device)
    evaluation_model = build_model(arch, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = EMA(model, args.ema)
    config = {
        "schema": SCHEMA, "corpus_sha256": metadata["corpus_sha256"], "arch": arch,
        "seed": args.seed, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "ema": args.ema, "augment": args.augment,
        "train_volumes": args.train_volumes,
    }
    steps_per_epoch = math.ceil(len(train_set) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(0.03 * total_steps))
    checkpoint = args.out / "checkpoint.pt"
    args.out.mkdir(parents=True, exist_ok=True)
    history, best_model, best_loss, best_epoch = [], {}, math.inf, 0
    if args.resume:
        previous = torch.load(checkpoint, map_location=device, weights_only=True)
        if previous["config"] != config:
            raise ValueError("Resume requires the original dataset, architecture, seed and optimisation settings.")
        model.load_state_dict(previous["model"])
        ema.shadow = {k: v.to(device) for k, v in previous["ema"].items()}
        optimizer.load_state_dict(previous["optimizer"])
        history = previous["history"]
        best_model = previous["best_model"]
        best_epoch, best_loss = previous["best_epoch"], previous["best_loss"]
    elif checkpoint.exists():
        raise FileExistsError(f"{checkpoint} exists. Use --resume or choose another --out.")

    if args.epochs <= len(history):
        raise ValueError(f"Checkpoint already contains {len(history)} epochs. Set a larger --epochs value.")
    print(f"Device {device} | train {len(train_set)} windows | valid {len(valid_set)} draws | "
          f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    step = len(history) * steps_per_epoch
    for epoch in range(len(history) + 1, args.epochs + 1):
        epoch_seed = args.seed + 100 + epoch
        torch.manual_seed(epoch_seed)
        rng = torch.Generator(device=device).manual_seed(epoch_seed)
        order = torch.randperm(len(train_set), generator=rng, device=device)
        model.train()
        running = torch.zeros((), device=device)
        for indices in order.split(args.batch_size):
            batch = train_set[indices]
            if args.augment > 0:
                batch = transpose_batch(batch, rng, args.augment)
            noisy, time = make_train_pair(batch, rng)
            lr = learning_rate(step, total_steps, warmup, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = clean_token_loss(model(noisy, time), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model, step)
            running += loss.detach() * len(batch)
            step += 1
        train_loss = running.item() / len(train_set)
        ema.copy_to(evaluation_model)
        validation_loss = validate(evaluation_model, valid_set, valid_noisy, valid_time, max(256, args.batch_size))
        if not (math.isfinite(train_loss) and math.isfinite(validation_loss)):
            raise FloatingPointError("Nonfinite loss; the last completed checkpoint is retained.")
        history.append({"epoch": epoch, "train": train_loss, "validation": validation_loss, "lr": lr})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_model = {name: value.detach().to(device="cpu", copy=True)
                          for name, value in evaluation_model.state_dict().items()}
        save_checkpoint(checkpoint, {
            "config": config, "model": model.state_dict(), "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(), "best_model": best_model, "history": history,
            "best_epoch": best_epoch, "best_loss": best_loss, "torch_version": str(torch.__version__),
            "device": str(device), "parameters": sum(value.numel() for value in model.parameters()),
        })
        print(f"{epoch:4d}/{args.epochs}  train {train_loss:.4f}  valid {validation_loss:.4f}  "
              f"best {best_epoch}  lr {lr:.2e}", flush=True)
    print(f"Saved {checkpoint} (validation-selected epoch {best_epoch}).", flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("runs/base"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--augment", type=int, default=5, help="Maximum transposition in semitones; 0 disables.")
    parser.add_argument("--train-volumes", default="all", help="Comma separated volume prefixes, or all.")
    parser.add_argument("--seed", type=int, default=4721)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--resume", action="store_true", help="Continue up to the total --epochs from a completed epoch.")
    return parser.parse_args()


if __name__ == "__main__":
    train(arguments())
