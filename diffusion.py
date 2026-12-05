"""A discrete denoiser over integer melodies, with optional province conditioning.

The model is a pre-norm Transformer whose blocks are modulated by a condition vector
(DiT-style adaLN-zero).  The condition is the sum of three embeddings: the diffusion
step ``t``, the transposition amount ``s`` actually applied to the clip, and -- for the
conditioned variant only -- the province.  Zero-initialised modulation means the network
starts as an unconditional denoiser and learns to use whatever it is given, so a null
result for the province condition is a statement about the data rather than about a
badly wired conditioning path.

Everything else in the sampler follows the earlier project: the forward process replaces
a cell with a uniform draw from the vocabulary, and the reverse step is the exact
categorical bridge implied by that kernel, given the model's estimate of ``p(x_0)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from melody import (
    ALPHA, ALPHA_BAR, EVENT_VOCAB, GENE_SUSTAIN, GENE_VOCAB, N_DURATION, N_PITCH,
    N_PROVINCE, STEPS,
)

SPECS = {
    "gene": dict(vocab=GENE_VOCAB, length=128),
    "event": dict(vocab=EVENT_VOCAB, length=48),
}
SHIFT_RANGE = 5
N_SHIFT = 2 * SHIFT_RANGE + 1


def select_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This PyTorch build cannot use CUDA; pass --device cpu.")
    return device


@dataclass(frozen=True)
class Arch:
    width: int = 256
    depth: int = 6
    heads: int = 8
    dropout: float = 0.1

    @property
    def note(self) -> str:
        return f"w{self.width}d{self.depth}h{self.heads}"


class Block(nn.Module):
    """Pre-norm Transformer block with adaLN-zero conditioning."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * width, width), nn.Dropout(dropout),
        )
        self.modulation = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.modulation(
            F.silu(condition)).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        x = x + gate_a[:, None] * self.attention(h, h, h, need_weights=False)[0]
        h = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        return x + gate_f[:, None] * self.feedforward(h)


class Denoiser(nn.Module):
    def __init__(self, kind: str = "gene", width: int = 256, depth: int = 6, heads: int = 8,
                 dropout: float = 0.1, use_province: bool = True):
        super().__init__()
        spec = SPECS[kind]
        self.kind, self.vocab, self.length = kind, spec["vocab"], spec["length"]
        self.use_province = use_province
        self.token = nn.Embedding(self.vocab, width)
        self.position = nn.Embedding(self.length, width)
        self.step = nn.Embedding(STEPS + 1, width)
        self.transpose = nn.Embedding(N_SHIFT, width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.head = nn.Linear(width, self.vocab)
        # Constructed last so that a conditioned and an unconditioned model built from
        # the same seed agree on every other tensor.
        self.province = nn.Embedding(N_PROVINCE, width) if use_province else None

    def forward(self, noisy: torch.Tensor, step: torch.Tensor,
                province: torch.Tensor | None = None,
                shift: torch.Tensor | None = None) -> torch.Tensor:
        batch = noisy.shape[0]
        position = self.position(torch.arange(noisy.shape[1], device=noisy.device))
        condition = self.step(step)
        condition = condition + self.transpose(
            torch.zeros_like(step) if shift is None else shift + SHIFT_RANGE)
        if self.province is not None:
            condition = condition + self.province(
                torch.full((batch,), N_PROVINCE - 1, device=noisy.device)
                if province is None else province)
        x = self.token(noisy) + position
        for block in self.blocks:
            x = block(x, condition)
        return self.head(self.norm(x))


def build_model(kind: str, arch: dict, device: torch.device, use_province: bool = True,
                seed: int | None = None) -> Denoiser:
    if seed is not None:
        torch.manual_seed(seed)
    model = Denoiser(kind=kind, use_province=use_province, **arch)
    return model.to(device)


class EMA:
    """A float shadow copy of the weights, warmed up so early epochs are judged fairly."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module, step: int = 10**9) -> None:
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


# --------------------------------------------------------------- transposition
def pitch_mask(tokens: torch.Tensor, kind: str) -> torch.Tensor:
    """True where a token carries a pitch (i.e. is neither a rest nor a sustain)."""
    if kind == "gene":
        return (tokens >= 1) & (tokens < GENE_SUSTAIN)
    return (tokens // N_DURATION) >= 1


def pitch_index(tokens: torch.Tensor, kind: str) -> torch.Tensor:
    return tokens if kind == "gene" else tokens // N_DURATION


def transpose(tokens: torch.Tensor, shifts: torch.Tensor, kind: str) -> torch.Tensor:
    """Apply one constant transposition per row, leaving rests and sustains alone."""
    mask = pitch_mask(tokens, kind)
    if kind == "gene":
        moved = tokens + shifts[:, None]
    else:
        moved = tokens + shifts[:, None] * N_DURATION
    return torch.where(mask, moved, tokens)


def transpose_room(tokens: torch.Tensor, kind: str, limit: int) -> torch.Tensor:
    """Largest symmetric transposition keeping every pitch inside the vocabulary."""
    mask = pitch_mask(tokens, kind)
    index = pitch_index(tokens, kind)
    high = torch.where(mask, index, torch.zeros_like(index)).max(dim=1).values
    low = torch.where(mask, index, torch.full_like(index, 10**6)).min(dim=1).values
    return torch.minimum((N_PITCH - 1) - high, low - 1).clamp(min=0, max=limit)


def augment(tokens: torch.Tensor, rng: torch.Generator, kind: str,
            limit: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random constant transposition; returns the new tokens and the applied shift."""
    if limit <= 0:
        return tokens, torch.zeros(len(tokens), dtype=torch.long, device=tokens.device)
    room = transpose_room(tokens, kind, limit)
    draw = torch.rand(len(tokens), device=tokens.device, generator=rng)
    shifts = (draw * (2 * room + 1)).floor().long() - room
    return transpose(tokens, shifts, kind), shifts


# ------------------------------------------------------------------ corruption
def make_train_pair(clean: torch.Tensor, rng: torch.Generator, kind: str,
                    limit: int = 0, province: torch.Tensor | None = None):
    """Corrupted state, step, transposed target, applied shift in [-limit, limit], province."""
    device = clean.device
    if limit > 0:
        clean_shifted, shift = augment(clean, rng, kind, limit)
    else:
        clean_shifted = clean
        shift = torch.zeros(len(clean), dtype=torch.long, device=device)
    step = torch.randint(1, STEPS + 1, (len(clean),), device=device, generator=rng)
    keep = torch.as_tensor(ALPHA_BAR, device=device, dtype=torch.float32)[step, None]
    kept = torch.rand(clean.shape, device=device, generator=rng) < keep
    fresh = torch.randint(0, SPECS[kind]["vocab"], clean.shape, device=device, generator=rng)
    return torch.where(kept, clean_shifted, fresh), step, clean_shifted, shift, province


def cross_entropy(logits: torch.Tensor, clean: torch.Tensor, vocab: int) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, vocab), clean.reshape(-1))


# --------------------------------------------------------------------- sampler
def reverse_probabilities(clean_probs: torch.Tensor, current: torch.Tensor,
                         a_t: float, a_prev: float) -> torch.Tensor:
    """Exact mixture of categorical bridges, given the predicted clean-token marginal.

    ``a_t`` and ``a_prev`` are the cumulative keep probabilities of the current and the
    target step.  Consecutive steps pass ``ALPHA_BAR[t]`` and ``ALPHA_BAR[t-1]``; a jump
    over several steps is exact too, because the replacement kernel is closed under
    composition (the keep probabilities simply multiply).
    """
    if a_prev >= 1.0 - 1e-12:
        return clean_probs
    k = clean_probs.shape[-1]
    observed = F.one_hot(current, k).to(clean_probs.dtype)
    # The forward step from t-1 to t keeps a fraction alpha_t, so abar_t = alpha_t abar_{t-1}.
    alpha_t = 0.0 if a_prev <= 0.0 else min(1.0, a_t / a_prev)
    weighted = clean_probs / ((1 - a_t) / k + a_t * observed)
    prior = a_prev * weighted + (1 - a_prev) / k * weighted.sum(dim=-1, keepdim=True)
    probability = ((1 - alpha_t) / k + alpha_t * observed) * prior
    return probability / probability.sum(dim=-1, keepdim=True)


def schedule(total: int, steps: int) -> list[int]:
    """Evenly spaced descending checkpoints, always including the final step to zero."""
    if steps >= total:
        return list(range(total, 0, -1))
    cuts = [(total * index) // steps for index in range(steps + 1)]
    checkpoints = sorted({total - value for value in cuts if value < total}, reverse=True)
    return checkpoints or [total]


@torch.inference_mode()
def reverse_path(model: Denoiser, noisy: torch.Tensor, start: int, rng: torch.Generator,
                 province: torch.Tensor | None = None, shift: torch.Tensor | None = None,
                 keep_condition: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
                 temperature: float = 1.0, save_at: tuple[int, ...] = (0,),
                 steps: int | None = None) -> dict[int, torch.Tensor]:
    """Ancestral sampling from x_start, optionally with pinned observations.

    ``keep_condition`` maps a step to (values, mask): positions written back after each
    update.  It is used only for the inpainting side branch, never for the headline
    generation or reconstruction results.
    """
    state = noisy
    snapshots = {start: state} if start in save_at else {}
    checkpoints = schedule(start, steps) if steps else list(range(start, 0, -1))
    for index, t in enumerate(checkpoints):
        target = checkpoints[index + 1] if index + 1 < len(checkpoints) else 0
        step = torch.full((len(noisy),), t, dtype=torch.long, device=noisy.device)
        logits = model(state, step, province, shift)
        if temperature != 1.0:
            logits = logits / temperature
        probability = reverse_probabilities(
            logits.float().softmax(dim=-1), state, float(ALPHA_BAR[t]), float(ALPHA_BAR[target]))
        state = torch.multinomial(probability.flatten(0, 1), 1, generator=rng).reshape(state.shape)
        if keep_condition is not None and t in keep_condition:
            values, mask = keep_condition[t]
            state = torch.where(mask, values, state)
        if target in save_at:
            snapshots[target] = state
    return snapshots


@torch.inference_mode()
def clean_posterior(model: Denoiser, noisy: torch.Tensor, t: int,
                    province: torch.Tensor | None = None,
                    shift: torch.Tensor | None = None,
                    rng: torch.Generator | None = None, sample: bool = True) -> torch.Tensor:
    """One-shot estimate of x_0 given x_t: a draw, or the per-position mode."""
    if t == 0:
        return noisy
    step = torch.full((len(noisy),), t, dtype=torch.long, device=noisy.device)
    probability = model(noisy, step, province, shift).float().softmax(dim=-1)
    if sample and rng is not None:
        return torch.multinomial(probability.flatten(0, 1), 1, generator=rng).reshape(noisy.shape)
    return probability.argmax(dim=-1)


def restore(path, device: torch.device, use_ema: bool = True):
    """Load a trained checkpoint and return (model, config) with the selected weights."""
    payload = torch.load(path, map_location=device, weights_only=True)
    config = payload["config"]
    arch = dict(config["arch"])
    model = build_model(config["encoding"], arch, device,
                        use_province=config["condition"]).eval()
    state = payload["best_model"] if use_ema else payload["model"]
    model.load_state_dict({k: v.to(device) for k, v in state.items()})
    return model, config, payload
