"""Simulated EEG with planted control states and planted artifacts.

This is the Python stand-in for SEREEGA (which needs MATLAB and EEGLAB). The
recipe is the same one SEREEGA uses: put sources in a head model, give each a
time course, and project to the electrodes through a lead field.

    electrodes(t) = lead_field @ sources(t) + artifacts(t) + sensor noise

Head model: MNE's four-layer sphere, with the 22 EEG + 3 EOG channels of
BCI IV 2a, so simulated sessions pass through the same preprocessing.

What is planted, and known exactly:

  Cortical states (segment kind "imagery"), cued, 4 s, repeated across trials
  and across two sessions:
    mu_erd_C3    the mu rhythm under C3 drops by 70 %
    mu_erd_C4    the same under C4
    beta_on_Cz   a 20 Hz source under Cz switches on
    theta_on_Fz  a 6 Hz source under Fz switches on

  Cued artifacts (segment kind "artifact"). They are as sustained and as
  repeatable as the cortical states, so discovery should find them and the
  veto has to reject them:
    jaw_clench     broadband muscle noise from both temporal muscles
    eye_movements  horizontal saccades

  Always present: 1/f background from random dipoles, a parietal alpha rhythm,
  sensor noise, and spontaneous blinks. With sim.blink_task_ratio below 1 the
  blinks are held back during a task and come out just after it, so the eyes
  behave differently in task and in rest without causing any planted state.

Signal-to-noise: subject i gets snr_db[(i - 1) % len(snr_db)]. It is the RMS of
the planted change at its peak electrode over the RMS of the 4-40 Hz
background there.

Session 2 differs from session 1 the way a second day does: new noise, a
different background level and alpha strength, and per-electrode gain changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..montage import montage_1005
from ..recording import Recording, make_segments
from .bnci2a import EEG_NAMES, EOG_NAMES

NAME = "sim"

STATES: dict[str, dict] = {
    "mu_erd_C3": dict(site="C3", freq=None, mode="erd"),   # freq None = subject's mu
    "mu_erd_C4": dict(site="C4", freq=None, mode="erd"),
    "beta_on_Cz": dict(site="Cz", freq=20.0, mode="on"),
    "theta_on_Fz": dict(site="Fz", freq=6.0, mode="on"),
}
ARTIFACT_CLASSES = ["jaw_clench", "eye_movements"]
ALPHA_SITE = "POz"
ERD_DEPTH = 0.7

FIXATION_S = 2.0
TASK_S = 4.0
BREAK_S = (1.5, 2.5)
LEAD_S = 2.0

BACKGROUND_UV = 8.0     # median broadband RMS of the brain background
SENSOR_NOISE_UV = 1.0
BLINK_UV = 150.0        # at the EOG channels
SACCADE_UV = 120.0
EMG_UV = 25.0           # RMS next to the muscle


# ----------------------------------------------------------------------------
# signal building blocks
# ----------------------------------------------------------------------------

def _shaped_noise(rng, n_rows: int, n: int, shape: np.ndarray) -> np.ndarray:
    """White noise with its amplitude spectrum multiplied by `shape`; unit RMS."""
    spec = rng.standard_normal((n_rows, shape.size)) + 1j * rng.standard_normal((n_rows, shape.size))
    x = np.fft.irfft(spec * shape, n=n, axis=1)
    return x / x.std(axis=1, keepdims=True)


def _pink(rng, n_rows: int, n: int, sfreq: float) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1.0 / sfreq)
    f[0] = f[1]
    return _shaped_noise(rng, n_rows, n, 1.0 / np.sqrt(f))  # power ~ 1/f


def _narrowband(rng, n: int, sfreq: float, f0: float, fwhm: float = 2.5) -> np.ndarray:
    """A rhythm at f0 whose amplitude and phase wander, like a real one."""
    f = np.fft.rfftfreq(n, 1.0 / sfreq)
    return _shaped_noise(rng, 1, n, np.exp(-0.5 * ((f - f0) / (fwhm / 2.355)) ** 2))[0]


def _band_noise(rng, n_rows: int, n: int, sfreq: float, lo: float, hi: float) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1.0 / sfreq)
    return _shaped_noise(rng, n_rows, n, ((f >= lo) & (f <= hi)).astype(float))


def _smooth(x: np.ndarray, sfreq: float, seconds: float) -> np.ndarray:
    k = max(int(round(seconds * sfreq)), 1)
    if k < 3:
        return x
    w = np.hanning(k)
    return np.convolve(x, w / w.sum(), mode="same")


def _envelope(n: int, sfreq: float, spans: list[tuple[float, float]], ramp_s: float = 0.25) -> np.ndarray:
    """1 inside the (onset, duration) spans, 0 outside, with smooth edges."""
    env = np.zeros(n)
    for onset, dur in spans:
        env[int(round(onset * sfreq)): int(round((onset + dur) * sfreq))] = 1.0
    return _smooth(env, sfreq, ramp_s)


def _blinks(rng, n: int, sfreq: float, rate_hz: float = 0.25, min_gap_s: float = 1.0,
            held_back: np.ndarray | None = None, keep: float = 1.0, thin_rng=None) -> np.ndarray:
    """Blink pulses. Where `held_back` is true, a blink survives with probability
    `keep`; `thin_rng` makes that choice, so the blink times themselves do not
    depend on it."""
    out = np.zeros(n)
    pulse = np.hanning(int(round(0.35 * sfreq)))
    t = rng.exponential(1.0 / rate_hz)
    while t * sfreq + pulse.size < n:
        i = int(t * sfreq)
        if held_back is None or keep >= 1.0 or not held_back[i] or thin_rng.random() < keep:
            out[i: i + pulse.size] += pulse
        t += min_gap_s + rng.exponential(1.0 / rate_hz)
    return out


def _saccades(rng, n: int, sfreq: float, dwell_s: float = 0.6) -> np.ndarray:
    """Gaze stepping left and right: a smoothed square wave in [-1, 1]."""
    step = int(round(dwell_s * sfreq))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    x = np.empty(n)
    for i in range(0, n, step):
        x[i: i + step] = sign
        sign = -sign
    return _smooth(x, sfreq, 0.04)


# ----------------------------------------------------------------------------
# head model
# ----------------------------------------------------------------------------

def _positions(names: list[str], sfreq: float) -> dict[str, np.ndarray]:
    """Head-frame positions (metres) of any standard 10-05 electrode names."""
    info = mne.create_info(names, sfreq, "eeg")
    info.set_montage(montage_1005(), verbose="ERROR")
    return {ch["ch_name"]: ch["loc"][:3].copy() for ch in info["chs"]}


def _falloff(elec: np.ndarray, source: np.ndarray, d_ref: float, power: float) -> np.ndarray:
    d = np.linalg.norm(elec - source, axis=1)
    return (d_ref / np.maximum(d, d_ref)) ** power


@dataclass
class SubjectModel:
    subject: int
    snr_db: float
    mu_freq: float
    alpha_freq: float
    g_named: dict[str, np.ndarray]           # site -> topography, peak = +1
    g_bg: np.ndarray                         # (n_eeg, n_background)
    bg_scale: float                          # microvolts per unit background
    bg_band_rms: np.ndarray                  # 4-40 Hz background RMS per electrode
    amp: dict[str, float] = field(default_factory=dict)   # state -> source amplitude
    alpha_amp: float = 0.0
    w_blink: np.ndarray | None = None
    w_saccade: np.ndarray | None = None
    w_emg: tuple[np.ndarray, np.ndarray] | None = None

    def state_freq(self, state: str) -> float:
        return STATES[state]["freq"] or self.mu_freq


def build_subject(subject: int, cfg) -> SubjectModel:
    sim = cfg.sim
    rng = np.random.default_rng([sim.seed, subject, 9001])
    sfreq = sim.sfreq
    info = mne.create_info(EEG_NAMES, sfreq, "eeg")
    info.set_montage(montage_1005(), verbose="ERROR")
    elec = np.array([ch["loc"][:3] for ch in info["chs"]])

    sphere = mne.make_sphere_model("auto", "auto", info, verbose="ERROR")
    r0 = np.asarray(sphere["r0"], dtype=float)
    radius = float(sphere["layers"][-1]["rad"])

    # Named sources sit under their electrode and point outward (radial).
    sites = sorted({s["site"] for s in STATES.values()} | {ALPHA_SITE})
    rr, nn = [], []
    for site in sites:
        u = elec[EEG_NAMES.index(site)] - r0
        u /= np.linalg.norm(u)
        rr.append(r0 + 0.75 * radius * u)
        nn.append(u)
    # Background: random dipoles in the upper part of the brain volume.
    n_bg = sim.n_background_dipoles
    u = rng.standard_normal((8 * n_bg, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u = u[u[:, 2] > -0.2][:n_bg]
    rr_bg = r0 + rng.uniform(0.45, 0.78, (n_bg, 1)) * radius * u
    nn_bg = rng.standard_normal((n_bg, 3))
    nn_bg /= np.linalg.norm(nn_bg, axis=1, keepdims=True)
    rr_all = np.vstack([np.array(rr), rr_bg])
    nn_all = np.vstack([np.array(nn), nn_bg])

    src = mne.setup_volume_source_space(pos=dict(rr=rr_all, nn=nn_all), verbose="ERROR")
    fwd = mne.make_forward_solution(info, trans=None, src=src, bem=sphere,
                                    meg=False, eeg=True, verbose="ERROR")
    lead = fwd["sol"]["data"]  # (n_eeg, 3 * n_sources), free orientation
    if lead.shape[1] != 3 * len(rr_all):
        raise RuntimeError("forward model dropped sources; check dipole positions")
    gains = np.stack([lead[:, 3 * i: 3 * i + 3] @ nn_all[i] for i in range(len(rr_all))], axis=1)

    g_named = {}
    for i, site in enumerate(sites):
        g = gains[:, i]
        g_named[site] = g / g[np.argmax(np.abs(g))]
    g_bg = gains[:, len(sites):]

    # Scale the background to a realistic level, then measure it in 4-40 Hz.
    n_cal = int(60 * sfreq)
    bg = g_bg @ _pink(rng, n_bg, n_cal, sfreq)
    bg_scale = BACKGROUND_UV * rng.uniform(0.8, 1.2) / np.median(bg.std(axis=1))
    bg = bg_scale * bg + SENSOR_NOISE_UV * rng.standard_normal(bg.shape)
    sos = butter(4, [4.0, 40.0], btype="band", fs=sfreq, output="sos")
    bg_band_rms = sosfiltfilt(sos, bg, axis=1).std(axis=1)

    snr_db = float(sim.snr_db[(subject - 1) % len(sim.snr_db)])
    model = SubjectModel(
        subject=subject, snr_db=snr_db,
        mu_freq=float(rng.uniform(9.5, 12.5)), alpha_freq=float(rng.uniform(9.0, 11.0)),
        g_named=g_named, g_bg=g_bg, bg_scale=float(bg_scale), bg_band_rms=bg_band_rms,
    )
    ratio = 10 ** (snr_db / 20)
    for state, spec in STATES.items():
        peak = int(np.argmax(np.abs(g_named[spec["site"]])))
        change = ERD_DEPTH if spec["mode"] == "erd" else 1.0
        model.amp[state] = float(ratio * bg_band_rms[peak] / change)
    model.alpha_amp = float(bg_band_rms[EEG_NAMES.index(ALPHA_SITE)])

    # Artifact generators sit outside the brain, so they get a distance falloff
    # instead of a lead field.
    extra = _positions(["Fp1", "Fp2", "T7", "T8"], sfreq)
    eye_l = extra["Fp1"] + np.array([0.0, 0.01, -0.035])
    eye_r = extra["Fp2"] + np.array([0.0, 0.01, -0.035])
    w_l, w_r = _falloff(elec, eye_l, 0.03, 1.5), _falloff(elec, eye_r, 0.03, 1.5)
    model.w_blink = 0.5 * (w_l + w_r)
    model.w_saccade = w_r - w_l
    down = np.array([0.0, 0.0, -0.02])
    model.w_emg = (_falloff(elec, extra["T7"] + down, 0.04, 2.0),
                   _falloff(elec, extra["T8"] + down, 0.04, 2.0))
    return model


# ----------------------------------------------------------------------------
# sessions and runs
# ----------------------------------------------------------------------------

@dataclass
class SessionState:
    elec_gain: np.ndarray
    bg_scale: float
    alpha_scale: float


def _session_state(model: SubjectModel, session_idx: int, seed: int) -> SessionState:
    rng = np.random.default_rng([seed, model.subject, session_idx, 9002])
    n = len(EEG_NAMES)
    if session_idx == 0:
        return SessionState(np.ones(n), 1.0, 1.0)
    return SessionState(
        elec_gain=np.clip(rng.normal(1.0, 0.08, n), 0.7, 1.3),
        bg_scale=float(rng.uniform(0.85, 1.15)),
        alpha_scale=float(rng.uniform(0.7, 1.3)),
    )


def _spans(rows: list[dict], label: str) -> list[tuple[float, float]]:
    return [(r["onset_s"], r["duration_s"]) for r in rows if r["label"] == label]


def _simulate(model: SubjectModel, state: SessionState, rows: list[dict],
              duration: float, sfreq: float, rng, blink_task_ratio: float = 1.0, thin_rng=None,
              eye_leak_gain: float = 1.0) -> np.ndarray:
    """EEG and EOG for one run, in microvolts: (25, n_samples)."""
    n = int(round(duration * sfreq))
    n_eeg = len(EEG_NAMES)

    eeg = model.bg_scale * state.bg_scale * (model.g_bg @ _pink(rng, model.g_bg.shape[1], n, sfreq))
    eeg += SENSOR_NOISE_UV * rng.standard_normal((n_eeg, n))

    slow = _smooth(rng.standard_normal(n), sfreq, 4.0)
    wander = np.clip(1.0 + 0.4 * slow / slow.std(), 0.2, 2.0)   # alpha waxes and wanes
    alpha = model.alpha_amp * state.alpha_scale * wander * _narrowband(rng, n, sfreq, model.alpha_freq, 2.0)
    eeg += np.outer(model.g_named[ALPHA_SITE], alpha)

    for name, spec in STATES.items():
        on = _envelope(n, sfreq, _spans(rows, name))
        level = (1.0 - ERD_DEPTH * on) if spec["mode"] == "erd" else on
        rhythm = model.amp[name] * level * _narrowband(rng, n, sfreq, model.state_freq(name))
        eeg += np.outer(model.g_named[spec["site"]], rhythm)

    in_task = np.zeros(n, dtype=bool)
    task_ends = []
    for r in rows:
        if r["trial"] >= 0 and r["kind"] in ("imagery", "artifact"):
            end = r["onset_s"] + r["duration_s"]
            in_task[int(round(r["onset_s"] * sfreq)): int(round(end * sfreq))] = True
            task_ends.append(end)
    blink_pulses = _blinks(rng, n, sfreq, held_back=in_task, keep=blink_task_ratio, thin_rng=thin_rng)
    if blink_task_ratio < 1.0:
        # A held-back blink comes out once the task is over.
        pulse = np.hanning(int(round(0.35 * sfreq)))
        for end in task_ends:
            i = int((end + thin_rng.uniform(0.2, 1.8)) * sfreq)
            if thin_rng.random() >= blink_task_ratio and i + pulse.size < n:
                blink_pulses[i: i + pulse.size] = np.maximum(blink_pulses[i: i + pulse.size], pulse)
    blink = BLINK_UV * blink_pulses
    saccade = SACCADE_UV * _saccades(rng, n, sfreq) * _envelope(n, sfreq, _spans(rows, "eye_movements"), 0.05)
    eeg += eye_leak_gain * (np.outer(model.w_blink, blink) + np.outer(model.w_saccade, saccade))

    jaw = _envelope(n, sfreq, _spans(rows, "jaw_clench"))
    if jaw.any():
        hi = min(110.0, sfreq / 2 - 5.0)
        shared = _band_noise(rng, 2, n, sfreq, 20.0, hi)        # one per side
        local = _band_noise(rng, n_eeg, n, sfreq, 20.0, hi)     # muscle noise is patchy
        for side, w in enumerate(model.w_emg):
            eeg += EMG_UV * jaw * (0.7 * np.outer(w, shared[side]) + 0.3 * w[:, None] * local)

    eeg *= state.elec_gain[:, None]

    fz = eeg[EEG_NAMES.index("Fz")]
    eog = np.stack([blink - saccade, 1.15 * blink, blink + saccade])
    eog += 4.0 * _pink(rng, 3, n, sfreq) + 0.1 * fz
    return np.vstack([eeg, eog])


def _task_plan(rng, trials_per_class: int, trial_no: int) -> tuple[list[dict], float, int]:
    classes = list(STATES) + ARTIFACT_CLASSES
    order = rng.permutation(np.repeat(np.arange(len(classes)), trials_per_class))
    rows, t = [], LEAD_S
    for c in order:
        label = classes[c]
        kind = "imagery" if label in STATES else "artifact"
        cue = t + FIXATION_S
        gap = float(rng.uniform(*BREAK_S))
        rows.append(dict(onset_s=t, duration_s=FIXATION_S, kind="fixation", label="",
                         trial=trial_no, cue_s=np.nan, flag=0))
        rows.append(dict(onset_s=cue, duration_s=TASK_S, kind=kind, label=label,
                         trial=trial_no, cue_s=cue, flag=int(kind == "artifact")))
        rows.append(dict(onset_s=cue + TASK_S, duration_s=gap, kind="break", label="",
                         trial=trial_no, cue_s=np.nan, flag=0))
        t = cue + TASK_S + gap
        trial_no += 1
    return rows, t + LEAD_S, trial_no


def simulate_session(model: SubjectModel, session_idx: int, cfg) -> list[Recording]:
    sim = cfg.sim
    state = _session_state(model, session_idx, sim.seed)
    info = mne.create_info(EEG_NAMES + EOG_NAMES, sim.sfreq, ["eeg"] * 22 + ["eog"] * 3)

    plans: list[tuple[list[dict], float]] = [
        ([dict(onset_s=0.0, duration_s=sim.rest_block_s, kind="rest", label="eyes_open",
               trial=-1, cue_s=np.nan, flag=0)], sim.rest_block_s),
        ([dict(onset_s=0.0, duration_s=sim.eye_block_s, kind="artifact", label="eye_movements",
               trial=-1, cue_s=np.nan, flag=0)], sim.eye_block_s),
    ]
    trial_no = 0
    for run_idx in range(sim.n_runs):
        rng = np.random.default_rng([sim.seed, model.subject, session_idx, run_idx, 9003])
        rows, duration, trial_no = _task_plan(rng, sim.trials_per_class, trial_no)
        plans.append((rows, duration))

    recordings = []
    for run_idx, (rows, duration) in enumerate(plans):
        rng = np.random.default_rng([sim.seed, model.subject, session_idx, run_idx, 9004])
        thin_rng = np.random.default_rng([sim.seed, model.subject, session_idx, run_idx, 9005])
        data = _simulate(model, state, rows, duration, sim.sfreq, rng, sim.blink_task_ratio, thin_rng,
                         sim.eye_leak_gain)
        raw = mne.io.RawArray(data * 1e-6, info.copy(), verbose="ERROR")
        raw.set_montage(montage_1005(), verbose="ERROR")
        recordings.append(Recording(
            dataset=NAME, subject=f"{model.subject:03d}", session=str(session_idx + 1),
            run=f"{run_idx:02d}", raw=raw, segments=make_segments(rows),
            line_freq=cfg.datasets[NAME].line_freq,
        ))
    return recordings


def iter_sessions(subject: int, cfg):
    model = build_subject(subject, cfg)
    for session_idx in range(cfg.sim.n_sessions):
        yield str(session_idx + 1), simulate_session(model, session_idx, cfg)


def all_subjects(cfg) -> list[int]:
    return list(range(1, cfg.sim.n_subjects + 1))


def ground_truth(cfg) -> dict:
    """Everything that was planted, for scoring discovery and the veto."""
    subjects = {}
    for subject in all_subjects(cfg):
        m = build_subject(subject, cfg)
        subjects[f"{subject:03d}"] = dict(
            snr_db=m.snr_db, mu_freq=m.mu_freq, alpha_freq=m.alpha_freq,
            states={
                name: dict(
                    site=spec["site"], mode=spec["mode"], freq=m.state_freq(name),
                    source_amplitude_uv=m.amp[name],
                    topography=m.g_named[spec["site"]].round(4).tolist(),
                )
                for name, spec in STATES.items()
            },
            artifacts=dict(
                blink=m.w_blink.round(4).tolist(),
                saccade=m.w_saccade.round(4).tolist(),
                emg_left=m.w_emg[0].round(4).tolist(),
                emg_right=m.w_emg[1].round(4).tolist(),
            ),
        )
    return dict(
        ch_names=EEG_NAMES, eog_names=EOG_NAMES, erd_depth=ERD_DEPTH,
        snr_definition="RMS of the planted change at its peak electrode / RMS of the 4-40 Hz background there",
        cortical_states=list(STATES), artifact_classes=ARTIFACT_CLASSES, subjects=subjects,
    )
