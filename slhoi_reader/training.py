"""Fit a reader to per-question binary labels. Features are frozen before training."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .model import Reader, expand, quantize


@dataclass
class Questions:
    """Flatten valid [image,question] cells, keeping quantized vectors until minibatch use."""

    values: torch.Tensor
    scales: torch.Tensor
    gap: torch.Tensor
    labels: torch.Tensor
    columns: np.ndarray

    @classmethod
    def from_cache(cls, columns, values, scales, gap, labels, device="cpu"):
        columns = np.asarray(columns)
        if columns.ndim != 2 or columns.dtype.kind not in "iu" or columns.size == 0:
            raise ValueError("Expected a nonempty integer array [B,K] of question columns")
        if columns.min() < -1 or not (columns >= 0).any():
            raise ValueError("Use -1 for padding and supply at least one valid question")
        ordered = np.sort(columns, axis=1)
        if np.any((ordered[:, 1:] >= 0) & (np.diff(ordered, axis=1) == 0)):
            raise ValueError("A question may appear only once per image")
        valid = columns.reshape(-1) >= 0

        def select(x, trailing=()):
            tensor = torch.as_tensor(x, device=device)
            if tensor.shape != (*columns.shape, *trailing):
                raise ValueError("Feature, gap and label shapes must match the question grid")
            flat = tensor.flatten(0, 1)
            if valid.all():
                return flat.detach()
            return flat[torch.as_tensor(valid, device=device)].detach()

        y = select(labels).float()
        if not ((y == 0) | (y == 1)).all():
            raise ValueError("Presence labels must be 0 or 1")
        return cls(
            select(values, (2, 2048)),
            select(scales, (2, 32)),
            select(gap).float(),
            y,
            columns.flatten()[valid],
        )

    @classmethod
    def from_hidden(cls, columns, hidden, gap, labels, device="cpu"):
        """Quantize uncompressed hidden states with shape [B,K,2,2048]."""
        values, scales = quantize(torch.as_tensor(hidden).detach())
        return cls.from_cache(columns, values, scales, gap, labels, device)

    def features(self, idx):
        return expand(self.values[idx], self.scales[idx]), self.gap[idx]


@torch.no_grad()
def moments(data):
    """Compute normalization statistics only on the fitting fold."""
    m = torch.zeros(4097, device=data.gap.device, dtype=torch.float64)
    v = torch.zeros_like(m)
    n = len(data.gap)
    for begin in range(0, n, 4096):
        h, t = data.features(slice(begin, begin + 4096))
        u = torch.cat([h.flatten(-2), t[:, None]], -1).double()
        m += u.sum(0)
        v += u.square().sum(0)
    m /= n
    return m.float(), (v / n - m.square()).clamp_min(1e-6).sqrt().float()


def sample_pairs(data, rng):
    """Sample one negative image for each positive with a negative of the same class."""
    y = data.labels.cpu().numpy() > 0
    cat = data.columns
    order = np.argsort(cat[~y])
    neg = np.flatnonzero(~y)[order]
    keys, start, counts = np.unique(cat[neg], return_index=True, return_counts=True)
    pos = np.flatnonzero(y & np.isin(cat, keys))
    slot = np.searchsorted(keys, cat[pos])
    other = neg[start[slot] + rng.integers(counts[slot])]
    return np.stack([pos, other], 1)[rng.permutation(len(pos))]


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    v = torch.cat([net(*data.features(slice(i, i + 4096))) for i in range(0, len(data.gap), 4096)])
    return float(F.binary_cross_entropy_with_logits(v, data.labels))


def fit(data, tune, *, mode="both", seed=131, weight=0.15, epochs=10, batch_size=1536):
    """Return the best model (by tuning BCE) and its training record."""
    if epochs < 1 or batch_size < 1 or weight < 0:
        raise ValueError("Use positive epochs/batch_size and a nonnegative ranking weight")
    device = data.gap.device
    if tune.gap.device != device:
        raise ValueError("Move both folds to the same device")
    torch.manual_seed(seed)
    net = Reader(mode).to(device)
    mean, scale = moments(data)
    net.mean.copy_(mean)
    net.scale.copy_(scale)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0004, weight_decay=0.05, fused=device.type == "cuda"
    )
    rng = np.random.default_rng(seed + 10001)
    n = len(data.gap)
    steps = math.ceil(n / batch_size)
    trace = []
    best = float("inf")
    for e in range(epochs):
        net.train()
        order = torch.as_tensor(rng.permutation(n), device=device)
        pair = torch.as_tensor(sample_pairs(data, rng), device=device)
        each = math.ceil(len(pair) / steps)
        for j, idx in enumerate(order.split(batch_size)):
            ij = pair[j * each : (j + 1) * each].flatten()
            all_idx = torch.cat([idx, ij])
            frac = (e * steps + j + 1) / (steps * epochs)
            optimizer.param_groups[0]["lr"] = (
                0.0004 * min(1.0, frac / 0.05) * (0.55 + 0.45 * math.cos(math.pi * frac))
            )
            optimizer.zero_grad(set_to_none=True)
            z = net(*data.features(all_idx))
            bce = F.binary_cross_entropy_with_logits(z[: len(idx)], data.labels[idx])
            wins = z[len(idx) :].view(-1, 2)
            rank = F.softplus(wins[:, 1] - wins[:, 0]).mean() if len(wins) else 0.0
            (bce + weight * rank).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
        b = evaluate(net, tune)
        if not math.isfinite(b):
            raise FloatingPointError("Nonfinite tuning loss")
        trace.append(b)
        if b < best:
            best = b
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    record = dict(
        seed=seed,
        mode=mode,
        weight=weight,
        tune=trace,
        epoch=1 + int(np.argmin(trace)),
        npairs=len(pair),
        params=sum(p.numel() for p in net.parameters()),
    )
    return net.eval(), record
