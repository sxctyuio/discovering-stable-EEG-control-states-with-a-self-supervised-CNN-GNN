"""Plant known states into real recordings, to test the veto where the truth is known.

The simulator tests the veto against a simulated background. This puts the
same kind of known signal on top of a real one. In a random share of a
session's cued trials, for the length of the task period, one of these is
added to the recording:

  planted_beta_Cz    a 20 Hz rhythm from a source under Cz        brain: must be kept
  planted_theta_Fz   a 6 Hz rhythm from a source under Fz         brain: must be kept
  planted_jaw        jaw-muscle noise, 20-110 Hz, at the temples  artifact: must be vetoed
  planted_eye        the subject's own eye movements, replayed    artifact: must be vetoed

The trial keeps its place and timing and gets the planted name as its label,
so discovery's label-based scoring shows what became of each planted state.
Which trials get which is random and has nothing to do with the trial's real
class.

Where the signals come from:
  - Brain rhythms use the simulator's head model (a dipole under the electrode,
    spread to all electrodes by a four-layer sphere), scaled against this
    session's own 4-40 Hz level at the peak electrode (plant.snr_db). A tenth of
    the Fz signal reaches the eye channels, as in the simulator, because real
    frontal activity does.
  - Jaw noise uses the simulator's muscle topography and amplitude.
  - Eye movements are pieces of the session's eye-movement calibration run: its
    eye channels are added to the eye channels, and the same pieces, times the
    fitted leakage coefficients (see eog.py), to the EEG. With eye removal on,
    this is subtracted again exactly, so planted_eye should then disappear;
    with eog_regression_scale below 1 a known share of it stays.

Needs the 22-channel BCI IV 2a montage, which the simulated dataset shares.
"""

from __future__ import annotations

import logging

import numpy as np

from .config import Config
from .eog import EYE_LABEL, FIT_BAND, fit_eog_regression
from .loaders import sim
from .loaders.bnci2a import EEG_NAMES
from .recording import Recording

log = logging.getLogger(__name__)

BRAIN = {"planted_beta_Cz": dict(site="Cz", freq=20.0), "planted_theta_Fz": dict(site="Fz", freq=6.0)}
ARTIFACTS = ["planted_jaw", "planted_eye"]
PLANTED = list(BRAIN) + ARTIFACTS
EYE_TAPER_S = 0.1


def is_planted(label: str) -> bool:
    return str(label).startswith("planted_")


def _band_rms(recordings: list[Recording], lo: float, hi: float) -> np.ndarray:
    """Per electrode, the session's RMS in the encoder band after average reference."""
    total, n = np.zeros(len(EEG_NAMES)), 0
    for rec in recordings:
        r = rec.raw.copy().pick("eeg")
        r.filter(lo, hi, picks="eeg", verbose="ERROR")
        x = r.get_data() * 1e6
        x -= x.mean(axis=0, keepdims=True)
        total += (x ** 2).sum(axis=1)
        n += x.shape[1]
    return np.sqrt(total / max(n, 1))


def _eye_bank(recordings: list[Recording]) -> np.ndarray | None:
    """The eye channels of the eye-movement calibration run, 0.5-30 Hz, in microvolts."""
    for rec in recordings:
        seg = rec.segments
        seg = seg[(seg["label"] == EYE_LABEL) & (seg["trial"] < 0)]
        if seg.empty:
            continue
        r = rec.raw.copy().pick("eog")
        r.filter(*FIT_BAND, picks="eog", verbose="ERROR")
        sfreq = rec.raw.info["sfreq"]
        a = int(round(seg["onset_s"].iloc[0] * sfreq))
        b = int(round((seg["onset_s"].iloc[0] + seg["duration_s"].iloc[0]) * sfreq))
        return r.get_data()[:, a:b] * 1e6
    return None


def plant_session(recordings: list[Recording], cfg: Config) -> dict:
    """Add the planted states to one session's recordings, in place. Returns how
    many trials got each."""
    first = recordings[0]
    eeg_names = [n for n, t in zip(first.raw.ch_names, first.raw.get_channel_types()) if t == "eeg"]
    eog_names = [n for n, t in zip(first.raw.ch_names, first.raw.get_channel_types()) if t == "eog"]
    if eeg_names != EEG_NAMES or not eog_names:
        raise ValueError("planting needs the 22 EEG channels of BCI IV 2a, in order, and eye channels")
    for rec in recordings:
        rec.raw.load_data(verbose="ERROR")
    plant = cfg.plant
    code = sum(ord(c) for c in first.session)
    rng = np.random.default_rng([plant.seed, int(first.subject), code, 9100])
    model = sim.build_subject(int(first.subject), cfg)

    carriers = [(i, row) for i, rec in enumerate(recordings)
                for row in rec.segments[(rec.segments["kind"] == "imagery") & (rec.segments["trial"] >= 0)].itertuples()]
    per_state = int(round(plant.share * len(carriers)))
    if per_state == 0:
        raise ValueError("too few trials to plant in")
    names = list(PLANTED)
    bank = _eye_bank(recordings)
    if bank is None:
        log.warning("%s sub-%s ses-%s: no eye-movement calibration run, so no planted_eye",
                    first.dataset, first.subject, first.session)
        names.remove("planted_eye")
    if per_state * len(names) > len(carriers):
        raise ValueError(f"plant.share {plant.share} times {len(names)} states is more than every trial")
    coef = fit_eog_regression(recordings).coef if "planted_eye" in names else None

    trial_runs = [recordings[i] for i in sorted({i for i, _ in carriers})]
    level = _band_rms(trial_runs, cfg.encoder_copy.l_freq, cfg.encoder_copy.h_freq)
    order = rng.permutation(len(carriers))
    assigned = {name: [carriers[j] for j in order[k * per_state: (k + 1) * per_state]]
                for k, name in enumerate(names)}

    eeg_idx = [first.raw.ch_names.index(n) for n in EEG_NAMES]
    eog_idx = [first.raw.ch_names.index(n) for n in eog_names]
    fz = EEG_NAMES.index("Fz")
    for i, rec in enumerate(recordings):
        mine = {name: [row for j, row in rows if j == i] for name, rows in assigned.items()}
        if not any(mine.values()):
            continue
        sfreq, n = rec.raw.info["sfreq"], rec.raw.n_times
        eeg, eog = np.zeros((len(EEG_NAMES), n)), np.zeros((len(eog_names), n))

        for name, spec in BRAIN.items():
            on = sim._envelope(n, sfreq, [(r.onset_s, r.duration_s) for r in mine[name]])
            g = model.g_named[spec["site"]]
            amplitude = 10 ** (plant.snr_db / 20) * level[int(np.argmax(np.abs(g)))]
            rhythm = amplitude * on * sim._narrowband(rng, n, sfreq, spec["freq"])
            eeg += np.outer(g, rhythm)
        eog += 0.1 * eeg[fz]

        jaw = sim._envelope(n, sfreq, [(r.onset_s, r.duration_s) for r in mine["planted_jaw"]])
        if jaw.any():
            hi = min(110.0, sfreq / 2 - 5.0)
            shared = sim._band_noise(rng, 2, n, sfreq, 20.0, hi)
            local = sim._band_noise(rng, len(EEG_NAMES), n, sfreq, 20.0, hi)
            for side, w in enumerate(model.w_emg):
                eeg += sim.EMG_UV * jaw * (0.7 * np.outer(w, shared[side]) + 0.3 * w[:, None] * local)

        for r in mine.get("planted_eye", []):
            a = int(round(r.onset_s * sfreq))
            length = min(int(round(r.duration_s * sfreq)), n - a, bank.shape[1])
            start = int(rng.integers(0, bank.shape[1] - length + 1))
            piece = bank[:, start: start + length].copy()
            piece -= piece.mean(axis=1, keepdims=True)
            ramp = int(round(EYE_TAPER_S * sfreq))
            taper = np.ones(length)
            taper[:ramp] = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
            taper[-ramp:] = taper[:ramp][::-1]
            piece *= taper
            eog[:, a: a + length] += piece
            eeg[:, a: a + length] += coef @ piece

        rec.raw._data[eeg_idx] += eeg * 1e-6
        rec.raw._data[eog_idx] += eog * 1e-6
        for name, rows in mine.items():
            hit = rec.segments.index.isin([r.Index for r in rows])
            rec.segments.loc[hit, "label"] = name
            if name in ARTIFACTS:
                rec.segments.loc[hit, "kind"] = "artifact"
        rec.notes = dict(rec.notes, planted={name: len(rows) for name, rows in mine.items() if rows})
    return {name: len(rows) for name, rows in assigned.items()}


def _unplanted(fates):
    """The cued trials nothing was planted in, leaving out a dataset's own artifact trials."""
    if not len(fates):
        return fates
    return fates[~fates["label"].map(is_planted) & (fates["kind"] != "artifact")]


def planted_summary(fates, clusters, n_subjects: int, eye_removed: bool = False):
    """What became of each planted state: one row per planted name, and a last
    row for the trials nothing was planted in.

    Counted in windows (the task windows of the first session that carry the
    planted label; see discovery.window_fates), because a state can hold
    several labels and a label can be spread over several states:

      found      share of its windows that landed in any state
      kept       share that landed in a state the veto let through
      vetoed     share that landed in a vetoed state
      candidate  share that landed in a candidate
      right      of the windows that landed in a state, the share judged
                 correctly: kept for a brain state, vetoed for an artifact
      subjects   subjects in which at least half its windows landed in a state
      checks     which checks fired on the states made mostly of it

    The veto judges states, not windows, and a planted trial still holds
    whatever the brain was doing in it. So some artifact windows landing in a
    kept state is expected: read `kept` for an artifact against the last row,
    which is how often a cued trial with nothing planted (and no artifact of
    its own) lands in a kept state.

    eye_removed: the data went through full eye removal, which subtracts the
    replayed eye movements again. planted_eye is then no artifact any more and
    is left out of the verdict.
    """
    import pandas as pd

    def row(name, truth, want, mine, checks=""):
        n = int(mine["n"].sum()) if len(mine) else 0
        kept = int(mine["kept"].sum()) if n else 0
        vetoed = int(mine["vetoed"].sum()) if n else 0
        placed = kept + vetoed
        found_in = int(((mine["kept"] + mine["vetoed"]) >= 0.5 * mine["n"]).sum()) if n else 0
        right = float("nan")
        if placed and want in ("kept", "vetoed"):
            right = (kept if want == "kept" else vetoed) / placed
        return dict(planted=name, truth=truth, want=want, subjects=f"{found_in}/{n_subjects}", windows=n,
                    found=placed / n if n else float("nan"), kept=kept / n if n else float("nan"),
                    vetoed=vetoed / n if n else float("nan"),
                    candidate=int(mine["candidate"].sum()) / n if n else float("nan"), right=right, checks=checks)

    rows = []
    for name in PLANTED:
        mine = fates[fates["label"] == name] if len(fates) else fates
        own = clusters[(clusters["top_tag"] == name) & (clusters["purity"] >= 0.5)] if len(clusters) else clusters
        checks = sorted({c for v in own["veto"].fillna("").astype(str) for c in v.split("+") if c}) if len(own) else []
        if name == "planted_eye" and eye_removed:
            rows.append(row(name, "removed by cleaning", "", mine, " ".join(checks)))
        else:
            brain = name in BRAIN
            rows.append(row(name, "brain" if brain else "artifact", "kept" if brain else "vetoed", mine, " ".join(checks)))
    rest = _unplanted(fates)
    rows.append(row("(nothing planted)", "", "", rest.groupby("subject", as_index=False).sum(numeric_only=True)
                    if len(rest) else rest))
    return pd.DataFrame(rows)


def planted_verdict(fates, eye_removed: bool = False) -> dict:
    """The numbers that sum the test up, over all planted windows that landed in a
    state, plus how often a trial with nothing planted lands in a kept state."""
    out = {}
    artifacts = [n for n in ARTIFACTS if not (n == "planted_eye" and eye_removed)]
    for truth, names in (("brain", list(BRAIN)), ("artifact", artifacts)):
        mine = fates[fates["label"].isin(names)] if len(fates) else fates
        kept, vetoed = (int(mine["kept"].sum()), int(mine["vetoed"].sum())) if len(mine) else (0, 0)
        out[truth] = dict(kept=kept, vetoed=vetoed, placed=kept + vetoed, windows=int(mine["n"].sum()) if len(mine) else 0)
    rest = _unplanted(fates)
    out["unplanted"] = dict(kept=int(rest["kept"].sum()) if len(rest) else 0,
                            windows=int(rest["n"].sum()) if len(rest) else 0)
    return out
