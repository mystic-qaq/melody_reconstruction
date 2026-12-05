"""Train one denoiser. This is the only entry point that updates weights.

A conditioned and an unconditioned model differ in exactly one embedding table; they are
built from the same seed, see the same batches in the same order and are shown the same
corrupted draws, so any difference between them is attributable to the condition.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

from diffusion import (
    EMA, SHIFT_RANGE, build_model, cross_entropy, make_train_pair, select_device,
)
from melody import DATA_DIR, SCHEMA, load_corpus

DEFAULTS = dict(epochs=300, batch_size=192, lr=8e-4, weight_decay=0.01, ema=0.999,
                width=256, depth=6, heads=8, dropout=0.1, augment=SHIFT_RANGE)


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
def validate(model, batch, batch_size: int) -> float:
    clean, noisy, step, shift, province = batch
    model.eval()
    total = 0.0
    for begin in range(0, len(clean), batch_size):
        piece = slice(begin, begin + batch_size)
        logits = model(noisy[piece], step[piece], province[piece], shift[piece])
        total += cross_entropy(logits, clean[piece], logits.shape[-1]).item() * len(clean[piece])
    return total / len(clean)


def train(arguments) -> None:
    if arguments.epochs < 1 or arguments.batch_size < 1 or arguments.lr <= 0:
        raise ValueError("epochs, batch size and learning rate must be positive.")
    metadata, corpus = load_corpus(arguments.data, arguments.kind)
    device = select_device(arguments.device)
    torch.set_float32_matmul_precision("high")
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.manual_seed(arguments.seed)

    tokens = torch.as_tensor(corpus["tokens"], dtype=torch.long, device=device)
    split = torch.as_tensor(corpus["split"], device=device)
    province = torch.as_tensor(corpus["province"], dtype=torch.long, device=device)
    train_set, train_province = tokens[split == 0], province[split == 0]
    valid_clean, valid_province = tokens[split == 1], province[split == 1]

    generator = torch.Generator(device=device).manual_seed(arguments.seed + 1)
    valid_noisy, valid_step, valid_clean, valid_shift, _ = make_train_pair(
        valid_clean, generator, arguments.kind, arguments.augment)
    valid = (valid_clean, valid_noisy, valid_step, valid_shift, valid_province)

    arch = dict(width=arguments.width, depth=arguments.depth, heads=arguments.heads,
                dropout=arguments.dropout)
    model = build_model(arguments.kind, arch, device,
                        use_province=arguments.condition, seed=arguments.seed)
    evaluation_model = build_model(arguments.kind, arch, device,
                                   use_province=arguments.condition, seed=arguments.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.lr,
                                  weight_decay=arguments.weight_decay)
    ema = EMA(model, arguments.ema)
    parameters = sum(value.numel() for value in model.parameters())
    config = {
        "schema": SCHEMA, "corpus_sha256": metadata["corpus_sha256"],
        "encoding": arguments.kind, "length": metadata["length"], "vocab": metadata["vocab"],
        "arch": arch, "seed": arguments.seed, "batch_size": arguments.batch_size,
        "lr": arguments.lr, "weight_decay": arguments.weight_decay, "ema": arguments.ema,
        "augment": arguments.augment, "epochs": arguments.epochs,
        "condition": bool(arguments.condition), "parameters": parameters,
        "train_windows": int((split == 0).sum()),
    }
    steps_per_epoch = math.ceil(len(train_set) / arguments.batch_size)
    total_steps = steps_per_epoch * arguments.epochs
    warmup = max(1, int(0.03 * total_steps))
    checkpoint = arguments.out / "checkpoint.pt"
    arguments.out.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists() and not arguments.resume:
        raise FileExistsError(f"{checkpoint} exists. Use --resume or choose another --out.")
    history, best_model, best_loss, best_epoch = [], {}, math.inf, 0
    if arguments.resume and checkpoint.exists():
        previous = torch.load(checkpoint, map_location=device, weights_only=True)
        def comparable(value):
            return {k: v for k, v in value.items() if k != "epochs"}
        if comparable(previous["config"]) != comparable(config):
            raise ValueError("Resume requires the original data, architecture and seed.")
        model.load_state_dict(previous["model"])
        ema.shadow = {k: v.to(device) for k, v in previous["ema"].items()}
        optimizer.load_state_dict(previous["optimizer"])
        history = previous["history"]
        best_model, best_epoch, best_loss = (
            previous["best_model"], previous["best_epoch"], previous["best_loss"])

    print(f"{arguments.kind}/{('P' if arguments.condition else 'A')} seed {arguments.seed} | "
          f"{len(train_set)} windows | {parameters:,} parameters | "
          f"{steps_per_epoch} steps/epoch", flush=True)
    step = len(history) * steps_per_epoch
    for epoch in range(len(history) + 1, arguments.epochs + 1):
        epoch_seed = arguments.seed + 100 + epoch
        torch.manual_seed(epoch_seed)
        rng = torch.Generator(device=device).manual_seed(epoch_seed)
        order = torch.randperm(len(train_set), generator=rng, device=device)
        model.train()
        running = torch.zeros((), device=device)
        for indices in order.split(arguments.batch_size):
            clean = train_set[indices]
            labels = train_province[indices]
            noisy, time, clean_shifted, shift, _ = make_train_pair(
                clean, rng, arguments.kind, arguments.augment, labels)
            lr = learning_rate(step, total_steps, warmup, arguments.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            logits = model(noisy, time, labels, shift)
            loss = cross_entropy(logits, clean_shifted, logits.shape[-1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model, step)
            running += loss.detach() * len(clean)
            step += 1
        train_loss = running.item() / len(train_set)
        ema.copy_to(evaluation_model)
        validation_loss = validate(evaluation_model, valid, max(256, arguments.batch_size))
        if not (math.isfinite(train_loss) and math.isfinite(validation_loss)):
            raise FloatingPointError("Nonfinite loss; the last complete checkpoint is kept.")
        history.append({"epoch": epoch, "train": train_loss,
                        "validation": validation_loss, "lr": lr})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_model = {name: value.detach().to(device="cpu", copy=True)
                          for name, value in evaluation_model.state_dict().items()}
        save_checkpoint(checkpoint, {
            "config": config, "model": model.state_dict(), "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(), "best_model": best_model, "history": history,
            "best_epoch": best_epoch, "best_loss": best_loss,
            "torch_version": str(torch.__version__), "device": str(device),
            "argv": sys.argv[1:],
        })
        if epoch % 10 == 0 or epoch == arguments.epochs:
            print(f"{epoch:4d}/{arguments.epochs}  train {train_loss:.4f}  "
                  f"valid {validation_loss:.4f}  best {best_epoch}  lr {lr:.2e}", flush=True)
    print(f"Done {checkpoint} (validation-selected epoch {best_epoch}, loss {best_loss:.4f}).",
          flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=("gene", "event"), default="gene")
    parser.add_argument("--condition", action="store_true",
                        help="inject the province embedding (model P); off gives model A")
    parser.add_argument("--seed", type=int, default=4721)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    for name, value in DEFAULTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=type(value),
                            default=value)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
