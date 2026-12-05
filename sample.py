"""Generation: start from pure noise and denoise.

Samples are drawn for each of the eleven provinces.  For the unconditioned model the
province label is carried along as a bookkeeping device only -- it is never fed to the
network -- so the same scoring code produces a matched control: the rate at which an
unconditioned model's output is identifiable as the province it was "asked" for is
exactly the chance level of the measurement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffusion import restore, reverse_path, select_device
from melody import PROVINCES, STEPS as TOTAL_STEPS, decode, write_json

STEP_CHOICES = (32, 16, 8, 4)


def generate(model, config, provinces: np.ndarray, steps: int,
             device: torch.device, seed: int, batch: int = 512) -> np.ndarray:
    vocab, length = config["vocab"], config["length"]
    generator = torch.Generator(device=device).manual_seed(seed)
    vocabulary = int(vocab)
    outputs = []
    labels = np.asarray(provinces)
    for begin in range(0, len(labels), batch):
        piece = labels[begin: begin + batch]
        noisy = torch.randint(0, vocabulary, (len(piece), length), device=device,
                              generator=generator)
        condition = (torch.as_tensor(piece, dtype=torch.long, device=device)
                     if config["condition"] else None)
        result = reverse_path(model, noisy, TOTAL_STEPS, generator,
                              province=condition, steps=steps)
        outputs.append(result[0].to(torch.int64).cpu().numpy())
    return np.concatenate(outputs).astype(np.uint16), labels


def main(arguments) -> None:
    device = select_device(arguments.device)
    torch.set_float32_matmul_precision("high")
    model, config, payload = restore(arguments.checkpoint, device)
    provinces = np.repeat(np.arange(len(PROVINCES)), arguments.count)
    name = Path(arguments.checkpoint).resolve().parent.name
    arguments.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "run": name, "encoding": config["encoding"], "condition": config["condition"],
        "checkpoint": str(arguments.checkpoint), "epoch": payload["best_epoch"],
        "parameters": config["parameters"], "count_per_province": arguments.count,
        "steps": {}, "provinces": list(PROVINCES),
    }
    for steps in arguments.steps:
        tokens, labels = generate(model, config, provinces, steps, device, arguments.seed)
        key = f"steps{steps}"
        np.savez_compressed(
            arguments.out / f"generation_{key}.npz",
            tokens=tokens, province=labels,
        )
        notes = [decode(config["encoding"], row) for row in tokens]
        summary["steps"][key] = {
            "samples": int(len(tokens)),
            "mean_notes": float(np.mean([len(p) for p, _ in notes])),
            "mean_ticks": float(np.mean([int(t.sum()) for _, t in notes])),
            "empty": int(sum(len(p) for p, _ in notes) == 0),
            "sustain_share": float(np.mean(tokens == 38)) if config["encoding"] == "gene" else None,
        }
        print(f"steps {steps:2d}: {len(tokens)} samples, "
              f"{summary['steps'][key]['mean_notes']:.1f} notes, "
              f"{summary['steps'][key]['mean_ticks']:.1f} sixteenths", flush=True)
    write_json(arguments.out / "generation.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256, help="samples per province")
    parser.add_argument("--seed", type=int, default=90210)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, nargs="+", default=list(STEP_CHOICES))
    main(parser.parse_args())
