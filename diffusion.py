"""Time-conditioned Transformer, exponential moving average and reverse samplers."""

from __future__ import annotations

import copy
from dataclasses import dataclass, asdict

import torch
from torch import nn
from torch.nn import functional as F

from melody import ALPHA, ALPHA_BAR, LENGTH, STEPS, VOCAB

DEFAULT_ARCH = dict(width=96, depth=3, heads=4, dropout=0.1)


@dataclass(frozen=True)
class Arch:
    width: int = 96
    depth: int = 3
    heads: int = 4
    dropout: float = 0.1

    @property
    def parameters_note(self) -> str:
        return f"w{self.width}-d{self.depth}-h{self.heads}"


def select_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use --device cpu, cuda or cuda:N.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This PyTorch installation cannot use CUDA. Install a CUDA build or use --device cpu.")
    return device


class Denoiser(nn.Module):
    def __init__(self, width: int = 96, depth: int = 3, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.pitch = nn.Embedding(VOCAB[0], width)
        self.duration = nn.Embedding(VOCAB[1], width)
        self.position = nn.Embedding(LENGTH, width)
        self.time = nn.Embedding(STEPS + 1, width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, heads, dim_feedforward=4 * width, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width)
        self.pitch_out = nn.Linear(width, VOCAB[0])
        self.duration_out = nn.Linear(width, VOCAB[1])

    def forward(self, noisy: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position = self.position(torch.arange(LENGTH, device=noisy.device))
        features = self.pitch(noisy[..., 0]) + self.duration(noisy[..., 1]) + position + self.time(t)[:, None]
        for layer in self.layers:
            features = layer(features)
        features = self.norm(features)
        return self.pitch_out(features), self.duration_out(features)


def build_model(arch: dict, device: torch.device) -> Denoiser:
    clean = {key: arch[key] for key in ("width", "depth", "heads", "dropout") if key in arch}
    return Denoiser(**clean).to(device)


class EMA:
    """Keeps a float shadow copy of the weights; used for evaluation and saving."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module, step: int = 10**9) -> None:
        # Warm up the horizon so early-epoch validation is not judged on the initialisation.
        decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for key, value in model.state_dict().items():
            target = self.shadow[key]
            if value.dtype.is_floating_point:
                target.mul_(decay).add_(value.detach().float(), alpha=1 - decay)
            else:
                target.copy_(value)

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}

    def copy_to(self, model: nn.Module) -> None:
        reference = model.state_dict()
        model.load_state_dict({k: v.to(dtype=reference[k].dtype) for k, v in self.shadow.items()})


def transpose_batch(clean: torch.Tensor, rng: torch.Generator, max_shift: int) -> torch.Tensor:
    """Random constant transposition that keeps every sounding pitch inside the vocabulary."""
    if max_shift <= 0:
        return clean
    pitches = clean[..., 0]
    sounding = pitches > 0
    high = torch.where(sounding, pitches, torch.zeros_like(pitches)).max(dim=1).values
    low = torch.where(sounding, pitches, torch.full_like(pitches, 10**6)).min(dim=1).values
    room = torch.minimum((VOCAB[0] - 1) - high, low - 1).clamp(min=0, max=max_shift)
    draw = torch.rand(len(clean), device=clean.device, generator=rng)
    shifts = (draw * (2 * room + 1)).floor().long() - room
    shifted = torch.where(sounding, pitches + shifts[:, None], pitches)
    return torch.stack((shifted, clean[..., 1]), dim=-1)


def make_train_pair(clean: torch.Tensor, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    device = clean.device
    time = torch.randint(1, STEPS + 1, (len(clean),), device=device, generator=rng)
    keep_probability = torch.as_tensor(ALPHA_BAR, device=device, dtype=torch.float32)[time, None, None]
    keep = torch.rand(clean.shape, device=device, generator=rng) < keep_probability
    resets = torch.stack([
        torch.randint(k, clean.shape[:2], device=device, generator=rng) for k in VOCAB
    ], dim=-1)
    return torch.where(keep, clean, resets), time


def clean_token_loss(logits: tuple[torch.Tensor, torch.Tensor], clean: torch.Tensor) -> torch.Tensor:
    pitch_loss = F.cross_entropy(logits[0].flatten(0, 1), clean[..., 0].reshape(-1))
    duration_loss = F.cross_entropy(logits[1].flatten(0, 1), clean[..., 1].reshape(-1))
    return (pitch_loss + duration_loss) / 2


def reverse_probabilities(clean_probs: torch.Tensor, current: torch.Tensor, t: int) -> torch.Tensor:
    """Exact mixture of categorical bridges, using predicted clean-token marginals."""
    if t == 1:
        return clean_probs
    k = clean_probs.shape[-1]
    observed = F.one_hot(current, k).to(clean_probs.dtype)
    alpha_t = float(ALPHA[t - 1])
    a_t = float(ALPHA_BAR[t])
    a_prev = float(ALPHA_BAR[t - 1])
    weighted = clean_probs / ((1 - a_t) / k + a_t * observed)
    prior = a_prev * weighted + (1 - a_prev) / k * weighted.sum(dim=-1, keepdim=True)
    probability = ((1 - alpha_t) / k + alpha_t * observed) * prior
    return probability / probability.sum(dim=-1, keepdim=True)


@torch.inference_mode()
def reverse_path(
    model: Denoiser, noisy: torch.Tensor, start: int, rng: torch.Generator,
    save_at: tuple[int, ...] = (0,),
    clamp: torch.Tensor | None = None, clamp_mask: torch.Tensor | None = None,
) -> dict[int, torch.Tensor]:
    """Ancestral sampling from x_start.

    With ``clamp``/``clamp_mask`` supplied, positions that were never corrupted are
    written back at every step, which turns the sampler into inpainting.
    """
    state = noisy
    snapshots = {start: state} if start in save_at else {}
    for t in range(start, 0, -1):
        time = torch.full((len(noisy),), t, dtype=torch.long, device=noisy.device)
        next_channels = []
        for channel, logits in enumerate(model(state, time)):
            probs = reverse_probabilities(logits.float().softmax(dim=-1), state[..., channel], t)
            sampled = torch.multinomial(probs.flatten(0, 1), 1, generator=rng).reshape(state.shape[:2])
            next_channels.append(sampled)
        state = torch.stack(next_channels, dim=-1)
        if clamp is not None and clamp_mask is not None:
            state = torch.where(clamp_mask, clamp, state)
        if t - 1 in save_at:
            snapshots[t - 1] = state
    return snapshots


@torch.inference_mode()
def clean_posterior(
    model: Denoiser, noisy: torch.Tensor, t: int, rng: torch.Generator | None = None,
    sample: bool = True,
) -> torch.Tensor:
    """One-shot estimate of x0 given x_t: either a draw or the per-position mode."""
    if t == 0:
        return noisy
    time = torch.full((len(noisy),), t, dtype=torch.long, device=noisy.device)
    channels = []
    for logits in model(noisy, time):
        probs = logits.float().softmax(dim=-1)
        if sample and rng is not None:
            channels.append(torch.multinomial(probs.flatten(0, 1), 1, generator=rng).reshape(noisy.shape[:2]))
        else:
            channels.append(probs.argmax(dim=-1))
    return torch.stack(channels, dim=-1)
