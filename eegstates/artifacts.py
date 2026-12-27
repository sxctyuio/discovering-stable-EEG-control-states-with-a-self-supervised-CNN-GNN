"""Per-window artifact features, computed on the wide-band copy.

These describe what the eyes, the muscles and gross movement were doing in a
window, and nothing about the brain rhythms the encoder copy keeps. The veto
asks whether they alone can explain a discovered state.

Every EEG-derived feature is taken from outside 4-30 Hz, where the states
live. A feature that touches that band (a power ratio with 8-30 Hz in it, a
peak-to-peak amplitude) "decodes" a genuine rhythm change and gets it vetoed.

Input windows are (n_windows, EEG channels then EOG channels, samples) in
microvolts, at the recording's native rate.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis

FRONTAL_POLE = ("Fp1", "Fp2", "Fpz", "AF7", "AF8")
SLOW_BAND = (0.5, 3.0)
HIGH_BAND_START = 30.0
EPS = 1e-12


def outer_ring(ch_pos: dict[str, list[float]], names: list[str], fraction: float = 1 / 3) -> list[int]:
    """Indices of the electrodes farthest from the vertex: where muscle shows first."""
    pos = np.array([ch_pos[n] for n in names])
    vertex = pos[names.index("Cz")] if "Cz" in names else pos[np.argmax(pos[:, 2])]
    dist = np.linalg.norm(pos - vertex, axis=1)
    n = max(2, int(round(fraction * len(names))))
    return sorted(np.argsort(-dist)[:n].tolist())


def artifact_features(x: np.ndarray, sfreq: float, eeg_names: list[str], eog_names: list[str],
                      ch_pos: dict[str, list[float]]) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(features, feature names, high-band log power per EEG channel).

    Eye      EOG amplitude per channel and per channel pair (a pair difference is a
             bipolar derivation, whatever the electrode layout), plus the signed mean
             of each pair, which carries gaze direction. Without EOG channels, slow
             power at the frontal pole stands in.
    Muscle   power above 30 Hz, at the outer ring and overall.
    Gross    power below 3 Hz (sway, cable pulls, electrode drift) and the largest
             kurtosis over the EEG (pops and spikes).
    """
    n_eeg = len(eeg_names)
    eeg, eog = x[:, :n_eeg], x[:, n_eeg: n_eeg + len(eog_names)]
    cols, names = [], []

    if eog.shape[1]:
        for i, name in enumerate(eog_names):
            cols.append(np.log(eog[:, i].std(axis=-1) + EPS))
            names.append(f"eog_rms_{name}")
        cols.append(np.log(np.ptp(eog, axis=-1).max(axis=1) + EPS))
        names.append("eog_ptp_max")
        for i, j in combinations(range(eog.shape[1]), 2):
            diff = eog[:, i] - eog[:, j]
            cols += [np.log(diff.std(axis=-1) + EPS), diff.mean(axis=-1)]
            names += [f"eog_rms_{eog_names[i]}-{eog_names[j]}", f"eog_mean_{eog_names[i]}-{eog_names[j]}"]
    else:
        frontal = [eeg_names.index(n) for n in FRONTAL_POLE if n in eeg_names]
        if frontal:
            f, p = welch(eeg[:, frontal], sfreq, nperseg=eeg.shape[-1], axis=-1)
            cols.append(np.log(p[..., (f > 0) & (f < 4)].mean(axis=(-1, -2)) + EPS))
            names.append("frontal_slow_power")

    f, p = welch(eeg, sfreq, nperseg=min(eeg.shape[-1], int(sfreq)), axis=-1)
    high_stop = min(100.0, sfreq / 2 - 5.0)
    high = np.log(p[..., (f >= HIGH_BAND_START) & (f <= high_stop)].mean(axis=-1) + EPS)
    ring = outer_ring(ch_pos, eeg_names)
    cols += [high[:, ring].mean(axis=1), high[:, ring].max(axis=1), high.mean(axis=1)]
    names += ["muscle_ring_mean", "muscle_ring_max", "muscle_all"]

    f, p = welch(eeg, sfreq, nperseg=eeg.shape[-1], axis=-1)     # whole window: 0.5 Hz steps
    slow = np.log(p[..., (f >= SLOW_BAND[0]) & (f <= SLOW_BAND[1])].mean(axis=-1) + EPS)
    cols += [slow.max(axis=1), slow.mean(axis=1), kurtosis(eeg, axis=-1).max(axis=1)]
    names += ["slow_power_max", "slow_power_mean", "eeg_kurtosis_max"]
    return np.column_stack(cols), names, high
