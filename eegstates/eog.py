"""Remove eye activity from the EEG by regression on the eye (EOG) channels.

    clean EEG(t) = EEG(t) - coef @ EOG(t)

`coef` (EEG channels x EOG channels) says how strongly each eye channel shows
up in each EEG channel. It is fitted once per session, by least squares, on the
session's eye-movement calibration run: there the eye channels hold almost
nothing but eye activity, so the fit is not pulled around by brain signals.
Volume conduction has no memory and no frequency dependence, so the same
coefficients are then subtracted from every run and in every band.

The fit uses 0.5-30 Hz. Blinks and saccades are strongest below 4 Hz, which is
where the coefficients can be measured best; above 30 Hz the eye channels pick
up muscle, which must not shape them.

What this cannot do:
  - The eye channels also pick up some frontal brain activity, so a little
    frontal EEG is subtracted along with the eyes. Fitting on the eye-movement
    run keeps that small; it is not zero.
  - It removes what is linear in the eye channels. Anything else that goes with
    eye behaviour (eyelid muscle above 30 Hz, the brain's own response to
    moving the eyes) stays.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .recording import Recording

log = logging.getLogger(__name__)

FIT_BAND = (0.5, 30.0)
EYE_LABEL = "eye_movements"


@dataclass
class EogFit:
    coef: np.ndarray            # (n_eeg, n_eog)
    runs: list[str]             # runs the fit used
    seconds: float              # how much data that was
    source: str                 # "calibration" or "all runs"
    explained: np.ndarray       # per EEG channel: share of 0.5-30 Hz variance explained on the fit data


def _calibration_mask(rec: Recording) -> np.ndarray | None:
    """Samples of this run inside an eye-movement calibration block (not a cued trial)."""
    seg = rec.segments
    seg = seg[(seg["label"] == EYE_LABEL) & (seg["trial"] < 0)]
    if seg.empty:
        return None
    sfreq = rec.raw.info["sfreq"]
    mask = np.zeros(rec.raw.n_times, dtype=bool)
    for onset, duration in zip(seg["onset_s"], seg["duration_s"]):
        mask[int(round(onset * sfreq)): int(round((onset + duration) * sfreq))] = True
    return mask


def _fit_data(rec: Recording, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = rec.raw.copy().pick(["eeg", "eog"])
    r.filter(*FIT_BAND, picks=["eeg", "eog"], verbose="ERROR")
    eeg, eog = r.get_data(picks="eeg")[:, mask] * 1e6, r.get_data(picks="eog")[:, mask] * 1e6
    return eeg - eeg.mean(axis=1, keepdims=True), eog - eog.mean(axis=1, keepdims=True)


def fit_eog_regression(recordings: list[Recording]) -> EogFit:
    """Leakage coefficients for one session."""
    picked = [(rec, mask) for rec in recordings if (mask := _calibration_mask(rec)) is not None]
    source = "calibration"
    if not picked:
        first = recordings[0]
        log.warning("%s sub-%s ses-%s: no eye-movement calibration run; fitting eye removal on all runs",
                    first.dataset, first.subject, first.session)
        picked = [(rec, np.ones(rec.raw.n_times, dtype=bool)) for rec in recordings]
        source = "all runs"
    parts = [_fit_data(rec, mask) for rec, mask in picked]
    eeg = np.concatenate([p[0] for p in parts], axis=1)
    eog = np.concatenate([p[1] for p in parts], axis=1)
    coef = np.linalg.lstsq(eog.T, eeg.T, rcond=None)[0].T
    explained = 1.0 - (eeg - coef @ eog).var(axis=1) / np.maximum(eeg.var(axis=1), 1e-12)
    return EogFit(coef=coef, runs=[rec.run for rec, _ in picked],
                  seconds=float(eeg.shape[1] / recordings[0].raw.info["sfreq"]),
                  source=source, explained=explained)


def max_abs_corr(eeg: np.ndarray, eog: np.ndarray) -> np.ndarray:
    """Per EEG channel: its largest absolute correlation with any eye channel."""
    a = eeg - eeg.mean(axis=1, keepdims=True)
    b = eog - eog.mean(axis=1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return np.abs(a @ b.T).max(axis=1)
