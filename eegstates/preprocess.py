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

With `eog_regression` on, eye activity is first subtracted from the EEG of both
copies (see eog.py). The eye channels themselves stay in the wide-band copy.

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
from .eog import FIT_BAND, EogFit, fit_eog_regression, max_abs_corr
from .recording import Recording
from .windows import window_table

log = logging.getLogger(__name__)

IQR_TO_SD = 1.349


def session_dir(out_dir: str | Path, dataset: str, subject: str, session: str) -> Path:
    return Path(out_dir) / dataset / f"sub-{subject}" / f"ses-{session}"


def _encoder_copy(raw: mne.io.BaseRaw, cfg: Config,
                  coef: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """(encoder copy in microvolts, the same without eye removal or None)."""
    enc = cfg.encoder_copy
    kinds = ["eeg"] if coef is None else ["eeg", "eog"]
    r = raw.copy().pick(kinds)
    r.filter(enc.l_freq, enc.h_freq, picks=kinds, verbose="ERROR")
    if abs(r.info["sfreq"] - enc.sfreq) > 1e-6:
        r.resample(enc.sfreq, verbose="ERROR")
    x = r.get_data(picks="eeg") * 1e6
    before = None
    if coef is not None:
        before = x - x.mean(axis=0, keepdims=True)
        x = x - coef @ (r.get_data(picks="eog") * 1e6)
    return x - x.mean(axis=0, keepdims=True), before


def _wide_copy(raw: mne.io.BaseRaw, line_freq: float, cfg: Config,
               coef: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """(wide-band copy, EEG then EOG; the EEG without eye removal or None)."""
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
    if "eog" not in kinds:
        return eeg - eeg.mean(axis=0, keepdims=True), None
    eog = r.get_data(picks="eog") * 1e6
    before = None
    if coef is not None:
        before = eeg - eeg.mean(axis=0, keepdims=True)
        eeg = eeg - coef @ eog
    eeg -= eeg.mean(axis=0, keepdims=True)
    return np.vstack([eeg, eog]), before


def _eog_report(fit: EogFit, scale: float, eeg_names: list[str], ss_before: np.ndarray, ss_after: np.ndarray,
                corr_before: list[np.ndarray], corr_after: list[np.ndarray]) -> dict:
    """What the eye removal did, for meta.json. The per-channel numbers are over
    the trial runs, which the fit never saw."""
    removed = 1.0 - ss_after / np.maximum(ss_before, 1e-12)
    report = dict(
        fit_runs=fit.runs, fit_seconds=round(fit.seconds, 1), fit_on=fit.source,
        fit_band_hz=list(FIT_BAND),
        coef=(fit.coef * scale).round(5).tolist(),     # as applied
        scale=float(scale),
        explained_fit=fit.explained.round(4).tolist(),
        # share of each channel's encoder-band variance that was eye activity
        removed_enc=removed.round(4).tolist(),
        removed_enc_max=dict(channel=eeg_names[int(removed.argmax())], share=float(removed.max().round(4))),
        removed_enc_median=float(np.median(removed).round(4)),
    )
    if corr_before:
        report.update(
            # largest correlation of each channel with an eye channel, wide-band copy
            corr_before=np.median(corr_before, axis=0).round(4).tolist(),
            corr_after=np.median(corr_after, axis=0).round(4).tolist(),
        )
    return report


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
    for rec in recordings:
        rec.raw.load_data(verbose="ERROR")
    fit = None
    if cfg.eog_regression and eog_names:
        fit = fit_eog_regression(recordings)
    elif cfg.eog_regression:
        log.warning("%s sub-%s ses-%s: no eye channels, so no eye removal",
                    first.dataset, first.subject, first.session)
    coef = None if fit is None else fit.coef * cfg.eog_regression_scale
    ss_before, ss_after = np.zeros(len(eeg_names)), np.zeros(len(eeg_names))
    corr_before, corr_after = [], []

    enc_arrays, run_meta = [], []
    for rec in recordings:
        flat = [n for n, s in zip(eeg_names, rec.raw.get_data(picks="eeg").std(axis=1)) if s == 0]
        if flat:
            log.warning("%s sub-%s ses-%s run-%s: flat channels %s",
                        rec.dataset, rec.subject, rec.session, rec.run, flat)
        enc, enc_before = _encoder_copy(rec.raw, cfg, coef)
        enc_arrays.append(enc)
        trial_run = _is_trial_run(rec) and bool((rec.segments["trial"] >= 0).any())
        if enc_before is not None and trial_run:
            ss_before += (enc_before ** 2).sum(axis=1)
            ss_after += (enc ** 2).sum(axis=1)
        meta = dict(run=rec.run, sfreq_native=float(rec.raw.info["sfreq"]),
                    n_enc=int(enc.shape[1]), n_wide=0, duration_s=float(rec.duration_s))
        if save_wide:
            wide, wide_before = _wide_copy(rec.raw, rec.line_freq, cfg, coef)
            np.save(out / f"run-{rec.run}_wide.npy", wide.astype(np.float32))
            if wide_before is not None and trial_run:
                eog = wide[len(eeg_names):]
                corr_before.append(max_abs_corr(wide_before, eog))
                corr_after.append(max_abs_corr(wide[: len(eeg_names)], eog))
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

    eog_report = None
    if fit is not None:
        eog_report = _eog_report(fit, cfg.eog_regression_scale, eeg_names, ss_before, ss_after,
                                 corr_before, corr_after)
        top = eog_report["removed_enc_max"]
        log.info("%s sub-%s ses-%s eye removal: fitted on run %s (%.0f s); took %.0f %% of the %g-%g Hz "
                 "variance at %s, %.1f %% at the median channel",
                 first.dataset, first.subject, first.session, "+".join(fit.runs), fit.seconds,
                 100 * top["share"], cfg.encoder_copy.l_freq, cfg.encoder_copy.h_freq, top["channel"],
                 100 * eog_report["removed_enc_median"])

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
        eog_regression=eog_report,
    ), indent=1))
    return windows
