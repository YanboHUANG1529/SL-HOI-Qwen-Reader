"""The two-layer reader and the blockwise storage format used in the experiments."""

import torch
from torch import nn

MODES = ("both", "last", "token", "hidden")


def quantize(x):
    """Store each group of 64 channels with one FP16 scale."""
    blocks = x.float().unflatten(-1, (-1, 64))
    scale = (blocks.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-6).half()
    values = (blocks / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return values.flatten(-2), scale.squeeze(-1)


def expand(values, scale):
    blocks = values.float().unflatten(-1, (-1, 64))
    return (blocks * scale.float().unsqueeze(-1)).flatten(-2)


class Reader(nn.Module):
    """Apply one shared readout independently to each (image, interaction) question."""

    def __init__(self, mode="both"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Expected one of {MODES}, got {mode!r}")
        self.mode = mode
        self.register_buffer("mean", torch.zeros(4097))
        self.register_buffer("scale", torch.ones(4097))
        self.proj = nn.Sequential(nn.Dropout(0.12), nn.Linear(4096, 64, bias=False))
        self.gap = nn.Linear(1, 64)
        self.out = nn.Sequential(nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, hidden, gap):
        """Return logits of shape [...] for [..., 2, 2048] states and [...] Yes/No gaps."""
        if hidden.shape[-2:] != (2, 2048) or gap.shape != hidden.shape[:-2]:
            raise ValueError("Expected hidden [..., 2, 2048] and gap [...]")
        h = ((hidden.flatten(-2).float() - self.mean[:-1]) / self.scale[:-1]).clamp(-8, 8)
        t = ((gap.float() - self.mean[-1]) / self.scale[-1]).clamp(-8, 8)
        # Remove inputs after standardization. All ablations share checkpoint structure.
        if self.mode == "last":
            h[..., :2048] = 0
        elif self.mode == "token":
            h = torch.zeros_like(h)
        elif self.mode == "hidden":
            t = torch.zeros_like(t)
        return self.out(self.proj(h) + self.gap(t[..., None])).squeeze(-1)

    @classmethod
    def load(cls, path, mode="both"):
        reader = cls(mode)
        reader.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return reader.eval().requires_grad_(False)
