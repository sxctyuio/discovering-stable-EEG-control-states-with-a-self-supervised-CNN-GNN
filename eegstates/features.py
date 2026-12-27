"""Hand-made window features: the label-free representation the learned
encoder has to beat.

Both take windows shaped (n_windows, channels, samples) from the encoder copy.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 40.0)}


def band_power(x: np.ndarray, sfreq: float, bands: dict[str, tuple[float, float]] | None = None) -> np.ndarray:
    """Log power per channel and band: (n_windows, channels * n_bands).

    Columns are ordered band by band: all channels for theta, then alpha, ...
    """
    bands = bands or BANDS
    f, p = welch(x, sfreq, nperseg=min(x.shape[-1], int(sfreq)), axis=-1)   # 1 Hz resolution
    feats = [np.log(p[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-12) for lo, hi in bands.values()]
    return np.concatenate(feats, axis=1)


def covariances(x: np.ndarray, shrinkage: float = 0.05) -> np.ndarray:
    """Channel covariance per window: (n_windows, channels, channels).

    The encoder copy is average-referenced, which makes every covariance
    singular. Shrinking toward a scaled identity keeps the matrix log finite.
    """
    x = x - x.mean(axis=-1, keepdims=True)
    c = x @ x.transpose(0, 2, 1) / x.shape[-1]
    n = c.shape[1]
    scale = np.trace(c, axis1=1, axis2=2)[:, None, None] / n
    return (1.0 - shrinkage) * c + shrinkage * scale * np.eye(n)


def _apply_to_eigenvalues(c: np.ndarray, fn) -> np.ndarray:
    w, v = np.linalg.eigh(c)
    return (v * fn(w)[..., None, :]) @ np.swapaxes(v, -1, -2)


def tangent_space(cov: np.ndarray, reference: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Riemannian tangent-space vectors: (n_windows, channels * (channels + 1) / 2).

    Each covariance is whitened by a reference matrix and passed through the
    matrix log, which turns the curved space of covariances into an ordinary
    vector space where k-means makes sense. The default reference is the mean
    of the matrices given, so calling this once per session recentres each
    session on itself without using any labels.
    """
    reference = cov.mean(axis=0) if reference is None else reference
    whiten = _apply_to_eigenvalues(reference, lambda e: e ** -0.5)
    logs = _apply_to_eigenvalues(whiten @ cov @ whiten, np.log)
    rows, cols = np.triu_indices(cov.shape[1])
    weight = np.where(rows == cols, 1.0, np.sqrt(2.0))    # keeps the Frobenius norm
    return logs[:, rows, cols] * weight, reference


def window_features(x: np.ndarray, sfreq: float, kind: str) -> np.ndarray:
    if kind == "bandpower":
        return band_power(x, sfreq)
    if kind == "riemann":
        return tangent_space(covariances(x))[0]
    raise ValueError(f"unknown feature kind '{kind}' (bandpower or riemann)")
