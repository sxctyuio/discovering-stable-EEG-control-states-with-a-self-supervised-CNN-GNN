"""The encoder: a per-electrode CNN feeding a graph network over the electrodes.

    window (electrodes x samples)
      -> per-electrode CNN     the same 1D convolutions over time for every
                               electrode; never across electrodes
      -> graph layers          each electrode is a node; at every time step a
                               node takes in its neighbours' features
      -> GRU over time         per node
      -> attention over nodes  one embedding for the window

Electrodes stay separate until the graph layers, so the graph decides how they
mix, and the same weights work for any number of electrodes: the electrode
layout comes in as the adjacency matrix, not as a layer shape. One encoder
can therefore be trained on a 64-electrode recording and run on a 22-electrode
one.

Three variants, for the ablations behind Gate A:
    "full"      as above
    "cnn_only"  no graph layers: nodes go straight to the pooling
    "gnn_only"  no CNN: each node starts from its band power over time

Two kinds of edges:
    "distance"     fixed: how near two electrodes are on the scalp
                   (distance_adjacency)
    "correlation"  recomputed for every window: how alike two electrodes'
                   feature sequences are

Needs PyTorch: pip install torch
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .features import BANDS
from .montage import montage_1005


def distance_adjacency(names: list[str], reach: float = 1.0, floor: float = 0.1) -> np.ndarray:
    """Edge weights from scalp distance: exp(-d^2 / (2 sigma^2)), zero below `floor`.

    sigma is `reach` times the typical distance from an electrode to its nearest
    neighbour, so the graph looks the same on a sparse cap and a dense one: an
    electrode is tied to its ring of neighbours and a little beyond. The
    diagonal is zero; the graph layers add self-loops.
    """
    positions = montage_1005().get_positions()["ch_pos"]
    lookup = {k.lower(): v for k, v in positions.items()}
    missing = [n for n in names if n.lower() not in lookup]
    if missing:
        raise ValueError(f"no standard position for: {', '.join(missing)}")
    p = np.array([lookup[n.lower()] for n in names])
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    nearest = np.where(np.eye(len(names), dtype=bool), np.inf, d).min(axis=1)
    sigma = reach * np.median(nearest)
    w = np.exp(-d ** 2 / (2 * sigma ** 2))
    w[w < floor] = 0.0
    np.fill_diagonal(w, 0.0)
    return w.astype(np.float32)


def normalise_adjacency(a: torch.Tensor) -> torch.Tensor:
    """Self-loops added, then D^-1/2 (A + I) D^-1/2 (Kipf & Welling). Works on
    (nodes, nodes) and on a batch of them."""
    a = a + torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    d = a.sum(dim=-1).clamp_min(1e-8).rsqrt()
    return d.unsqueeze(-1) * a * d.unsqueeze(-2)


class ElectrodeCNN(nn.Module):
    """(batch, electrodes, samples) -> (batch, electrodes, steps, dim).

    Four convolution blocks over time, each halving the length, applied to one
    electrode at a time with shared weights. With 320 samples in, 20 steps out:
    a step is a tenth of a second and sees about 0.4 s of signal.
    """

    def __init__(self, dim: int = 64, widths: tuple[int, ...] = (16, 32, 64), kernels: tuple[int, ...] = (15, 9, 9, 5),
                 dropout: float = 0.1):
        super().__init__()
        channels = [1, *widths, dim]
        blocks = []
        for i, k in enumerate(kernels):
            blocks += [nn.Conv1d(channels[i], channels[i + 1], k, stride=2, padding=k // 2),
                       nn.GroupNorm(min(8, channels[i + 1]), channels[i + 1]), nn.ELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        h = self.net(x.reshape(b * c, 1, t))                    # every electrode on its own
        return h.reshape(b, c, h.shape[1], h.shape[2]).transpose(2, 3)


class StepBandPower(nn.Module):
    """(batch, electrodes, samples) -> (batch, electrodes, steps, bands): log power
    in the four bands, in half-second frames a tenth of a second apart, each
    centred on its step. No weights."""

    def __init__(self, sfreq: float):
        super().__init__()
        self.n_fft, self.hop = int(round(sfreq / 2)), int(round(sfreq / 10))
        freqs = torch.fft.rfftfreq(self.n_fft, 1 / sfreq)
        self.register_buffer("bands", torch.stack([((freqs >= lo) & (freqs < hi)).float()
                                                   for lo, hi in BANDS.values()]), persistent=False)
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        spec = torch.stft(x.reshape(b * c, t), self.n_fft, self.hop, window=self.window, return_complex=True)
        power = spec.abs().pow(2).transpose(1, 2)[:, : t // self.hop]    # (b*c, steps, freqs)
        bands = power @ self.bands.T / self.bands.sum(dim=1)    # mean power per band
        return torch.log(bands + 1e-8).reshape(b, c, -1, len(BANDS))


class BandPowerNodes(nn.Module):
    """The "gnn_only" stand-in for the CNN: each node starts from its log band
    power over time (StepBandPower)."""

    def __init__(self, sfreq: float, dim: int = 64):
        super().__init__()
        self.power = StepBandPower(sfreq)
        self.project = nn.Linear(len(BANDS), dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.power(x))


class GraphLayer(nn.Module):
    """One graph convolution with a skip connection: every node adds in a
    weighted sum of its neighbours' features (and its own), at each time step."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # h: (batch, nodes, steps, dim); a: (nodes, nodes) or (batch, nodes, nodes)
        mixed = torch.einsum("...ij,bjtd->bitd", a, h)
        return self.norm(h + self.drop(torch.nn.functional.elu(self.linear(mixed))))


class Encoder(nn.Module):
    """(batch, electrodes, samples) and an adjacency -> (batch, embed_dim)."""

    def __init__(self, sfreq: float = 160.0, dim: int = 64, embed_dim: int = 128, graph_layers: int = 2,
                 variant: str = "full", edges: str = "distance", dropout: float = 0.1):
        super().__init__()
        if variant not in ("full", "cnn_only", "gnn_only"):
            raise ValueError("variant must be full, cnn_only or gnn_only")
        if edges not in ("distance", "correlation"):
            raise ValueError("edges must be distance or correlation")
        self.variant, self.edges = variant, edges
        self.config = dict(sfreq=sfreq, dim=dim, embed_dim=embed_dim, graph_layers=graph_layers,
                           variant=variant, edges=edges, dropout=dropout)
        self.nodes = BandPowerNodes(sfreq, dim) if variant == "gnn_only" else ElectrodeCNN(dim, dropout=dropout)
        self.graph = nn.ModuleList([] if variant == "cnn_only" else
                                   [GraphLayer(dim, dropout) for _ in range(graph_layers)])
        self.time = nn.GRU(dim, dim, batch_first=True)
        self.attend = nn.Linear(dim, 1)
        self.project = nn.Linear(dim, embed_dim)

    def node_features(self, x: torch.Tensor) -> torch.Tensor:
        """What each electrode looks like before any mixing: (batch, electrodes, steps, dim)."""
        return self.nodes(x)

    def adjacency_for(self, h: torch.Tensor, adjacency: torch.Tensor | None) -> torch.Tensor:
        if self.edges == "distance":
            if adjacency is None:
                raise ValueError("distance edges need an adjacency matrix (see distance_adjacency)")
            return normalise_adjacency(adjacency)
        # Correlation between the electrodes' feature sequences, for this window only.
        flat = h.flatten(2)
        flat = flat - flat.mean(dim=-1, keepdim=True)
        flat = flat / flat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        corr = (flat @ flat.transpose(1, 2)).abs()
        corr = corr * (1 - torch.eye(corr.shape[-1], device=corr.device))
        return normalise_adjacency(corr)

    def sequence(self, x: torch.Tensor, adjacency: torch.Tensor | None = None,
                 hidden: torch.Tensor | None = None, token: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Everything up to the readout: (per node and step, per node).

        `hidden` (batch, electrodes, steps), true where the input was hidden from
        the model, and `token`, a vector that stands in for the features there:
        used in pretraining (see pretrain.py), absent otherwise.
        """
        h = self.node_features(x)
        if hidden is not None:
            h = torch.where(hidden.unsqueeze(-1), token.to(h.dtype), h)
        if len(self.graph):
            a = self.adjacency_for(h, adjacency)
            for layer in self.graph:
                h = layer(h, a)
        b, c, steps, dim = h.shape
        out, last = self.time(h.reshape(b * c, steps, dim))     # over time, per node
        return out.reshape(b, c, steps, dim), last[-1].reshape(b, c, dim)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor | None = None,
                return_nodes: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _, nodes = self.sequence(x, adjacency)
        weights = torch.softmax(self.attend(nodes), dim=1)      # which electrodes matter for this window
        embedding = self.project((weights * nodes).sum(dim=1))
        return (embedding, nodes) if return_nodes else embedding


def matched(variant: str, target: int, sfreq: float = 160.0, **kwargs) -> "Encoder":
    """The variant at the width whose parameter count comes closest to `target`,
    so the ablations compare designs and not sizes."""
    best = None
    for dim in range(16, 257, 8):
        n = count_parameters(Encoder(sfreq=sfreq, dim=dim, variant=variant, **kwargs))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (dim, n)
    return Encoder(sfreq=sfreq, dim=best[0], variant=variant, **kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
