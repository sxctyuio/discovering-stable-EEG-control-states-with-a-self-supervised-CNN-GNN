"""Turn the recordings of one session into the two copies the plan calls for.

Encoder copy  (run-XX_enc.npy):  EEG only, band-pass 4-40 Hz, common average
                                 reference, resampled to one rate for every
                                 dataset, normalized per session. float32.
Wide-band copy (run-XX_wide.npy): EEG then EOG channels at the native rate,
                                 mains notch, 0.5 Hz high-pass, EEG re-referenced
                                 to the common average, in microvolts. float32.
                                 The artifact veto's muscle and eye features
                                 need the frequencies and channels the encoder
                                 copy throws away.

Both are stored as continuous runs (channels x samples). Windows are cut
lazily from them (see store.py), because 2 s windows at 0.5 s steps would
store every sample four times.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .config import Config
from .recording import Recording
from .windows import window_table

log = logging.getLogger(__name__)

IQR_TO_SD = 1.349


def session_dir(out_dir: str | Path, dataset: str, subject: str, session: str) -> Path:
    return Path(out_dir) / dataset / f"sub-{subject}" / f"ses-{session}"


def _encoder_copy(raw: mne.io.BaseRaw, cfg: Config) -> np.ndarray:
    enc = cfg.encoder_copy
    r = raw.copy().pick("eeg")
    r.filter(enc.l_freq, enc.h_freq, verbose="ERROR")
    if abs(r.info["sfreq"] - enc.sfreq) > 1e-6:
        r.resample(enc.sfreq, verbose="ERROR")
    x = r.get_data() * 1e6
    return x - x.mean(axis=0, keepdims=True)


def _wide_copy(raw: mne.io.BaseRaw, line_freq: float, cfg: Config) -> np.ndarray:
    wide = cfg.wide_copy
    kinds = ["eeg", "eog"] if "eog" in raw.get_channel_types() else ["eeg"]
    r = raw.copy().pick(kinds)
    nyquist = r.info["sfreq"] / 2
    if wide.notch:
        freqs = np.arange(line_freq, nyquist - 2.0, line_freq)
        if len(freqs):
            r.notch_filter(freqs, picks=kinds, verbose="ERROR")
    if wide.l_freq:
        r.filter(wide.l_freq, None, picks=kinds, verbose="ERROR")
    eeg = r.get_data(picks="eeg") * 1e6
    eeg -= eeg.mean(axis=0, keepdims=True)
    if "eog" in kinds:
        return np.vstack([eeg, r.get_data(picks="eog") * 1e6])
    return eeg


def _is_trial_run(rec: Recording) -> bool:
    return bool((rec.segments["trial"] >= 0).any() or (rec.segments["label"] == "rest").any())


def _norm_stats(arrays: list[np.ndarray], mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Robust centre and scale per channel over the whole session."""
    x = np.concatenate(arrays, axis=1)
    q25, med, q75 = np.percentile(x, [25, 50, 75], axis=1)
    scale = (q75 - q25) / IQR_TO_SD
    scale[scale <= 0] = 1.0
    if mode == "global":
        scale = np.full_like(scale, np.median(scale))
    elif mode == "none":
        return np.zeros_like(med), np.ones_like(scale)
    return med, scale


def preprocess_session(recordings: list[Recording], cfg: Config) -> pd.DataFrame:
    """Write both copies, the segment tables, meta.json and windows.csv for one
    session. Returns the session's window table."""
    first = recordings[0]
    out = session_dir(cfg.out_dir, first.dataset, first.subject, first.session)
    out.mkdir(parents=True, exist_ok=True)

    eeg_names = [n for n, t in zip(first.raw.ch_names, first.raw.get_channel_types()) if t == "eeg"]
    eog_names = [n for n, t in zip(first.raw.ch_names, first.raw.get_channel_types()) if t == "eog"]
    positions = {
        ch["ch_name"]: [float(v) for v in ch["loc"][:3]]
        for ch in first.raw.info["chs"] if ch["ch_name"] in eeg_names
    }

    save_wide = cfg.datasets[first.dataset].save_wide
    enc_arrays, run_meta = [], []
    for rec in recordings:
        rec.raw.load_data(verbose="ERROR")
        flat = [n for n, s in zip(eeg_names, rec.raw.get_data(picks="eeg").std(axis=1)) if s == 0]
        if flat:
            log.warning("%s sub-%s ses-%s run-%s: flat channels %s",
                        rec.dataset, rec.subject, rec.session, rec.run, flat)
        enc = _encoder_copy(rec.raw, cfg)
        enc_arrays.append(enc)
        meta = dict(run=rec.run, sfreq_native=float(rec.raw.info["sfreq"]),
                    n_enc=int(enc.shape[1]), n_wide=0, duration_s=float(rec.duration_s))
        if save_wide:
            wide = _wide_copy(rec.raw, rec.line_freq, cfg)
            np.save(out / f"run-{rec.run}_wide.npy", wide.astype(np.float32))
            meta["n_wide"] = int(wide.shape[1])
        rec.segments.to_csv(out / f"run-{rec.run}_segments.csv", index=False)
        run_meta.append(meta)

    # Normalize with statistics from the trial runs only: an eyes-closed or
    # eye-movement block would otherwise set the scale for the whole session.
    trial_arrays = [a for a, r in zip(enc_arrays, recordings) if _is_trial_run(r)] or enc_arrays
    center, scale = _norm_stats(trial_arrays, cfg.encoder_copy.normalize)
    for rec, enc in zip(recordings, enc_arrays):
        z = (enc - center[:, None]) / scale[:, None]
        np.save(out / f"run-{rec.run}_enc.npy", z.astype(np.float32))

    tables = []
    for rec, meta in zip(recordings, run_meta):
        usable = meta["n_enc"] / cfg.encoder_copy.sfreq
        if meta["n_wide"]:
            usable = min(usable, meta["n_wide"] / meta["sfreq_native"])
        t = window_table(rec.segments, usable, cfg.window)
        t.insert(0, "run", rec.run)
        tables.append(t)
    windows = pd.concat(tables, ignore_index=True)
    windows.insert(0, "session", first.session)
    windows.insert(0, "subject", first.subject)
    windows.insert(0, "dataset", first.dataset)
    windows.to_csv(out / "windows.csv", index=False)

    (out / "meta.json").write_text(json.dumps(dict(
        dataset=first.dataset, subject=first.subject, session=first.session,
        eeg_names=eeg_names, eog_names=eog_names, ch_pos_m=positions,
        wide_channels=eeg_names + eog_names if save_wide else [],
        sfreq_enc=cfg.encoder_copy.sfreq, line_freq=first.line_freq,
        units=dict(enc="robust z-score" if cfg.encoder_copy.normalize != "none" else "microvolts",
                   wide="microvolts"),
        norm=dict(mode=cfg.encoder_copy.normalize, center_uv=center.tolist(), scale_uv=scale.tolist()),
        encoder_copy=vars(cfg.encoder_copy), wide_copy=vars(cfg.wide_copy), window=vars(cfg.window),
        runs=run_meta,
        run_notes={r.run: r.notes for r in recordings if r.notes},
    ), indent=1))
    return windows
