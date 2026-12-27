"""EEGNet (Lawhern et al., 2018), the supervised reference model.

Written out here instead of imported so the baseline does not depend on a
model zoo's API. Kernel lengths follow the paper's rule of thumb (first
temporal kernel about half a second), adapted from its 128 Hz to our rate.
Needs PyTorch: pip install torch
"""

from __future__ import annotations

import torch
from torch import nn


def _odd(n: float) -> int:
    n = int(round(n))
    return n if n % 2 else n + 1


class EEGNet(nn.Module):
    """Input (batch, channels, samples) -> class scores (batch, n_classes)."""

    def __init__(self, n_channels: int, n_samples: int, n_classes: int, sfreq: float,
                 f1: int = 8, depth: int = 2, f2: int = 16, dropout: float = 0.5):
        super().__init__()
        k1, k2 = _odd(sfreq / 2), _odd(sfreq / 8)
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, (1, k1), padding=(0, k1 // 2), bias=False),
            nn.BatchNorm2d(f1),
        )
        # One spatial filter bank per temporal filter: a learned weighted sum of electrodes.
        self.spatial = nn.Conv2d(f1, f1 * depth, (n_channels, 1), groups=f1, bias=False)
        self.after_spatial = nn.Sequential(
            nn.BatchNorm2d(f1 * depth), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(f1 * depth, f1 * depth, (1, k2), padding=(0, k2 // 2), groups=f1 * depth, bias=False),
            nn.Conv2d(f1 * depth, f2, 1, bias=False),
            nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
        )
        self.classify = nn.Linear(f2 * (n_samples // 32), n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x.unsqueeze(1))
        x = self.after_spatial(self.spatial(x))
        x = self.separable(x)
        return self.classify(x.flatten(1))

    @torch.no_grad()
    def clip_weights(self) -> None:
        """The paper's max-norm constraints, applied after each optimizer step."""
        self.spatial.weight.copy_(torch.renorm(self.spatial.weight, p=2, dim=0, maxnorm=1.0))
        self.classify.weight.copy_(torch.renorm(self.classify.weight, p=2, dim=0, maxnorm=0.25))


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
