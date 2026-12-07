"""Does the condition actually move the output, and can it be steered?

Three checks that do not rely on the province probe being right about the world:

* **Noise-matched sweep.**  Fix the initial noise and draw one sample per province.
  Compare how far those eleven outputs sit from each other with how far two independent
  draws under one fixed condition sit from each other.  A condition that does nothing
  gives a ratio of one; the unconditioned model is the control.
* **Style transfer.**  Corrupt a real melody of province A and denoise it asking for
  province B.  The probe's verdict says whether the output followed the request or the
  source.
* **Transposition knob.**  Fix noise and province, vary the transposition condition, and
  check that the sounding register follows it.  This is the behaviour the previous
  project could not offer, because it transposed during training without telling the
  model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from diffusion import restore, reverse_path, select_device
from melody import (
    ALPHA_BAR, PROVINCES, STEPS, decode, load_corpus, write_json,
)
from style import LinearProbe, features

INTERVAL_RANGE = 12
TRANSFER_LEVEL = 16


def interval_histogram(midi: np.ndarray) -> np.ndarray:
    pitch = midi[midi > 0].astype(int)
    step = np.clip(np.diff(pitch), -INTERVAL_RANGE, INTERVAL_RANGE)
    hist = np.bincount(step + INTERVAL_RANGE, minlength=2 * INTERVAL_RANGE + 1).astype(float)
    return hist / max(1.0, hist.sum())


def tv(first: np.ndarray, second: np.ndarray) -> float:
    return float(0.5 * np.abs(first - second).sum())


def sample(model, noisy: torch.Tensor, province: torch.Tensor | None, shift: torch.Tensor | None,
           seed: int, device: torch.device, *, start: int) -> np.ndarray:
    generator = torch.Generator(device=device).manual_seed(seed)
    outputs = []
    for begin in range(0, len(noisy), 512):
        piece = slice(begin, begin + 512)
        outputs.append(reverse_path(
            model, noisy[piece], start, generator,
            province=None if province is None else province[piece],
            shift=None if shift is None else shift[piece])[0])
    return torch.cat(outputs).to(torch.int64).cpu().numpy()


def main(arguments) -> None:
    device = select_device(arguments.device)
    torch.set_float32_matmul_precision("high")
    model, config, payload = restore(arguments.checkpoint, device)
    probe, probe_metadata = LinearProbe.load(arguments.probe)
    kind, length, vocab = config["encoding"], config["length"], int(config["vocab"])
    rng = np.random.default_rng(arguments.seed)
    result = {"run": Path(arguments.checkpoint).resolve().parent.name,
              "encoding": kind, "condition": config["condition"],
              "probe": probe_metadata}

    # ---------------------------------------------------------------- sweep
    draws = arguments.draws
    base = rng.integers(0, vocab, size=(draws, length)).astype(np.int64)
    tiled = np.repeat(base, len(PROVINCES), axis=0)
    request = np.tile(np.arange(len(PROVINCES)), draws)
    zeros = np.zeros(len(tiled), dtype=np.int64)
    noisy = torch.as_tensor(tiled, device=device)
    condition = torch.as_tensor(request, device=device) if config["condition"] else None
    swept = sample(model, noisy, condition, torch.as_tensor(zeros, device=device),
                   arguments.seed + 1, device, start=STEPS)
    # A second draw from the same noise and one fixed condition measures sampler noise.
    repeat = np.repeat(base, 1, axis=0)
    fixed = np.full(len(repeat), arguments.reference_province, dtype=np.int64)
    second = sample(model, torch.as_tensor(repeat, device=device),
                    torch.as_tensor(fixed, device=device) if config["condition"] else None,
                    torch.as_tensor(np.zeros(len(repeat), dtype=np.int64), device=device),
                    arguments.seed + 2, device, start=STEPS)
    first_fixed = swept.reshape(draws, len(PROVINCES), length)[:, arguments.reference_province]
    histograms = np.stack([interval_histogram(decode(kind, row)[0]) for row in swept])
    histograms = histograms.reshape(draws, len(PROVINCES), -1)
    second_hist = np.stack([interval_histogram(decode(kind, row)[0]) for row in second])
    cross = []
    for index in range(draws):
        block = histograms[index]
        cross.extend(tv(block[i], block[j]) for i in range(len(block))
                     for j in range(i + 1, len(block)))
    within = [tv(first_hist, other) for first_hist, other in zip(histograms[:, arguments.reference_province],
                                                                second_hist)]
    blocks = [features(*decode(kind, row)) for row in swept]
    probability = probe.probability(blocks)
    order = np.argsort(-probability, axis=1)
    result["sweep"] = {
        "draws": draws, "cross_condition_tv": float(np.mean(cross)),
        "within_condition_tv": float(np.mean(within)),
        "ratio": float(np.mean(cross) / max(1e-9, np.mean(within))),
        "top1": float(np.mean(order[:, 0] == request)),
        "top3": float(np.mean((order[:, :3] == request[:, None]).any(axis=1))),
        "mean_rank": float(np.mean([np.argmax(order[i] == request[i]) for i in range(len(request))])),
    }
    print(f"sweep: cross {result['sweep']['cross_condition_tv']:.3f} "
          f"within {result['sweep']['within_condition_tv']:.3f} "
          f"ratio {result['sweep']['ratio']:.2f} top1 {result['sweep']['top1']:.3f}", flush=True)

    # -------------------------------------------------------- style transfer
    _, corpus = load_corpus(arguments.data, kind)
    test = np.flatnonzero(corpus["split"] == 2)
    province_of = corpus["province"][test].astype(int)
    chosen = []
    for index in range(len(PROVINCES)):
        picked = test[province_of == index][: arguments.transfer_per_province]
        chosen.extend((int(row), index) for row in picked)
    source = np.array([row for row, _ in chosen])
    source_province = np.array([label for _, label in chosen])
    clean = corpus["tokens"][source].astype(np.int64)
    keep = np.random.default_rng(arguments.seed + 5).random(clean.shape) < float(ALPHA_BAR[TRANSFER_LEVEL])
    noisy_np = np.where(keep, clean, rng.integers(0, vocab, size=clean.shape))
    noisy = torch.as_tensor(noisy_np, dtype=torch.long, device=device)
    matrix = np.zeros((len(PROVINCES), len(PROVINCES)), dtype=float)
    follow = np.zeros((len(PROVINCES), len(PROVINCES)), dtype=float)
    for target in range(len(PROVINCES)):
        request_target = np.full(len(source), target, dtype=np.int64)
        produced = sample(model, noisy,
                          torch.as_tensor(request_target, device=device) if config["condition"] else None,
                          torch.as_tensor(np.zeros(len(source), dtype=np.int64), device=device),
                          arguments.seed + 100 + target, device, start=TRANSFER_LEVEL)
        predicted = probe.scores([features(*decode(kind, row)) for row in produced]).argmax(axis=1)
        for origin in range(len(PROVINCES)):
            mask = source_province == origin
            matrix[origin, target] = float(np.mean(predicted[mask] == target))
            follow[origin, target] = float(np.mean(predicted[mask] == origin))
    result["transfer"] = {"start_step": TRANSFER_LEVEL,
                          "predicted_target": matrix.tolist(),
                          "predicted_source": follow.tolist(),
                          "per_province": arguments.transfer_per_province,
                          "mean_predicted_target": float(np.mean([matrix[i, j] for i in range(len(PROVINCES))
                                                                  for j in range(len(PROVINCES)) if i != j])),
                          "mean_predicted_source": float(np.mean([follow[i, j] for i in range(len(PROVINCES))
                                                                  for j in range(len(PROVINCES)) if i != j]))}
    print(f"transfer: target {result['transfer']['mean_predicted_target']:.3f} "
          f"source {result['transfer']['mean_predicted_source']:.3f}", flush=True)

    # ------------------------------------------------------------ transposition
    shift_draws = arguments.draws
    base = rng.integers(0, vocab, size=(shift_draws, length)).astype(np.int64)
    shifts = np.arange(-3, 4)
    tiled = np.repeat(base, len(shifts), axis=0)
    shift_label = np.tile(shifts, shift_draws).astype(np.int64)
    condition = np.full(len(tiled), arguments.reference_province, dtype=np.int64)
    produced = sample(model, torch.as_tensor(tiled, device=device),
                      torch.as_tensor(condition, device=device) if config["condition"] else None,
                      torch.as_tensor(shift_label, device=device), arguments.seed + 7, device, start=STEPS)
    midi = []
    for row in produced:
        pitch, _ = decode(kind, row)
        sounding = pitch[pitch > 0]
        midi.append(float(np.median(sounding)) if len(sounding) else np.nan)
    midi = np.array(midi)
    midi = midi.reshape(shift_draws, len(shifts))
    offset = np.nanmedian(midi, axis=0) - np.nanmedian(midi[:, shifts.tolist().index(0)])
    result["transposition"] = {"shifts": shifts.tolist(), "median_offset": offset.tolist(),
                              "slope": float(np.polyfit(shifts, offset, 1)[0]),
                              "correlation": float(np.corrcoef(shifts, offset)[0, 1])}
    print(f"transposition: slope {result['transposition']['slope']:.2f} "
          f"r {result['transposition']['correlation']:.2f}", flush=True)

    arguments.out.mkdir(parents=True, exist_ok=True)
    write_json(arguments.out / f"controllability_{Path(arguments.checkpoint).resolve().parent.name}.json",
               result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--probe", type=Path, default=Path("results/province_probe.npz"))
    parser.add_argument("--draws", type=int, default=96)
    parser.add_argument("--transfer-per-province", type=int, default=8)
    parser.add_argument("--reference-province", type=int, default=6)
    parser.add_argument("--seed", type=int, default=555)
    parser.add_argument("--device", default="auto")
    main(parser.parse_args())
