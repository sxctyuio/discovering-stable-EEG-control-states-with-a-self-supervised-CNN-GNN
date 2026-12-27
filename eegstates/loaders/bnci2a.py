"""BCI Competition IV dataset 2a (BNCI 2014-001), read from the .mat release.

Each subject has two files, A0xT.mat and A0xE.mat, one per recording day.
A file holds a list of runs. Runs without trials are the calibration block
that opens each session (eyes open, eyes closed, eye movements); MOABB's own
loader drops those, which is why this module reads the .mat files directly:
the eyes-open run feeds the rest model and the eye-movement run is the known
positive for the artifact veto.

The calibration runs are labelled from their signal, not their position in
the file. The dataset description gives the order as open, closed, movements
with lengths of 2, 1 and 1 minutes; the files do not follow it (the runs are
80-170 s long, and the high-alpha run comes first in 16 of the 17 sessions
that have three runs). So, per session:

    eye_movements  the run with the largest EOG amplitude
    eyes_closed    of the other two, the one with more alpha (8-13 Hz) at POz
    eyes_open      the remaining one

The decision and the numbers behind it are logged and saved in meta.json.

Trial timing, from the dataset description:
    0 s  fixation cross and beep
    2 s  cue (the imagery class)
    6 s  end of imagery, break until the next trial
"""

from __future__ import annotations

import logging
import shutil
import urllib.request
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch

from ..montage import montage_1005
from ..recording import Recording, make_segments

log = logging.getLogger(__name__)

NAME = "bnci2a"
ALL_SUBJECTS = list(range(1, 10))
SESSIONS = ("T", "E")
EEG_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]  # fmt: skip
EOG_NAMES = ["EOG1", "EOG2", "EOG3"]
FALLBACK_CLASSES = ["left_hand", "right_hand", "feet", "tongue"]

FIXATION_S = 2.0
IMAGERY_S = 4.0

# Tried in order. Both serve the same files.
MIRRORS = [
    "https://bnci-horizon-2020.eu/database/data-sets/001-2014/",
    "https://lampx.tugraz.at/~bci/database/001-2014/",
]
ALPHA_SITE = "POz"
# Below these margins a calibration label is logged as uncertain.
MIN_ALPHA_RATIO = 1.5
MIN_EOG_RATIO = 1.5
# Eye movements are slow. A 1 Hz high-pass removed enough of them to halve the
# gap between the eye-movement run and ordinary blinking, so the cut-off is
# 0.5 Hz, the same as the wide-band copy the rule was checked against.
EOG_HIGHPASS_HZ = 0.5


# ----------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------

def _download(name: str, dest_dir: Path, mirrors: list[str] | None = None) -> Path:
    """Fetch one file into dest_dir, trying each mirror in turn."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest, tmp = dest_dir / name, dest_dir / (name + ".part")
    errors = []
    for base in mirrors or MIRRORS:
        url = base + name
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "eegstates"})
            with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as f:
                shutil.copyfileobj(response, f)
            with open(tmp, "rb") as f:
                if not f.read(6) == b"MATLAB":
                    raise OSError("downloaded file is not a MATLAB file")
            tmp.replace(dest)
            log.info("downloaded %s", url)
            return dest
        except Exception as err:  # try the next mirror
            errors.append(f"{url}: {type(err).__name__}: {err}")
            tmp.unlink(missing_ok=True)
    raise ConnectionError(
        f"could not download {name}:\n  " + "\n  ".join(errors)
        + f"\nDownload it by hand into {dest_dir} and run again."
    )


def session_files(subject: int, raw_dir: str | None = None,
                  cache_dir: str | Path = "data/raw/bnci2a") -> dict[str, Path]:
    """Paths of the T and E files.

    raw_dir set: use exactly those files, never download.
    Otherwise:   use the copy in cache_dir, downloading it there if missing.
    """
    names = {s: f"A{subject:02d}{s}.mat" for s in SESSIONS}
    if raw_dir is not None:
        paths = {s: Path(raw_dir) / n for s, n in names.items()}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing BCI IV 2a files: {missing}")
        return paths
    cache = Path(cache_dir)
    return {s: cache / n if (cache / n).exists() else _download(n, cache) for s, n in names.items()}


# ----------------------------------------------------------------------------
# calibration runs
# ----------------------------------------------------------------------------

def _alpha_and_eog(x: np.ndarray, fs: float) -> tuple[float, float]:
    """Alpha power at POz (uV^2/Hz, common average reference) and EOG RMS (uV).

    x is one run as stored: samples x 25 channels, microvolts.
    """
    eeg = x[:, : len(EEG_NAMES)]
    poz = eeg[:, EEG_NAMES.index(ALPHA_SITE)] - eeg.mean(axis=1)
    f, p = welch(poz, fs, nperseg=int(2 * fs))
    alpha = float(p[(f >= 8) & (f <= 13)].mean())
    sos = butter(2, EOG_HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
    eog = float(sosfiltfilt(sos, x[:, len(EEG_NAMES):], axis=0).std())
    return alpha, eog


def label_calibration_runs(stats: list[tuple[float, float]]) -> tuple[list[tuple[str, str]], list[str]]:
    """(kind, label) per trial-free run from its (alpha, EOG) pair, plus warnings."""
    n = len(stats)
    if n == 1:
        # The dataset description says A04T's block holds only eye movements.
        return [("artifact", "eye_movements")], []
    if n != 3:
        return [("none", "eog_unknown")] * n, [f"{n} runs without trials, expected 3 or 1"]
    alpha = [s[0] for s in stats]
    eog = [s[1] for s in stats]
    move = int(np.argmax(eog))
    others = [i for i in range(3) if i != move]
    closed = max(others, key=lambda i: alpha[i])
    opened = next(i for i in others if i != closed)

    labels: list[tuple[str, str]] = [("", "")] * 3
    labels[move] = ("artifact", "eye_movements")
    labels[closed] = ("rest", "eyes_closed")
    labels[opened] = ("rest", "eyes_open")

    warnings = []
    if alpha[closed] < MIN_ALPHA_RATIO * alpha[opened]:
        warnings.append(f"eyes open/closed uncertain: alpha {alpha[closed]:.1f} vs {alpha[opened]:.1f}")
    if eog[move] < MIN_EOG_RATIO * max(eog[i] for i in others):
        warnings.append(f"eye-movement run uncertain: EOG {eog[move]:.0f} vs {max(eog[i] for i in others):.0f} uV")
    return labels, warnings


def _class_names(run) -> list[str]:
    names = [str(c).strip().lower().replace(" ", "_") for c in np.atleast_1d(run.classes)]
    return names if len(names) == 4 else FALLBACK_CLASSES


# ----------------------------------------------------------------------------
# sessions
# ----------------------------------------------------------------------------

def load_session(path: str | Path, subject: int, session: str, line_freq: float = 50.0) -> list[Recording]:
    """Every run in one .mat file as a Recording, calibration runs included."""
    mat = loadmat(str(path), struct_as_record=False, squeeze_me=True)
    runs = list(np.atleast_1d(mat["data"]))
    data = [np.asarray(r.X, dtype=float) for r in runs]
    is_cal = [np.size(r.trial) == 0 for r in runs]
    stats = [_alpha_and_eog(x, float(r.fs)) for x, r in zip(data, runs)]

    cal_idx = [i for i, c in enumerate(is_cal) if c]
    cal_labels, warnings = label_calibration_runs([stats[i] for i in cal_idx])
    trial_alpha = [stats[i][0] for i, c in enumerate(is_cal) if not c]
    trial_alpha = float(np.mean(trial_alpha)) if trial_alpha else float("nan")
    tag = Path(path).stem
    if cal_idx:
        parts = [f"{i:02d} {cal_labels[k][1]} (alpha {stats[i][0]:.1f}, EOG {stats[i][1]:.0f} uV)"
                 for k, i in enumerate(cal_idx)]
        log.info("%s calibration runs: %s; alpha in trial runs %.1f", tag, ", ".join(parts), trial_alpha)
    for w in warnings:
        log.warning("%s: %s", tag, w)

    recordings: list[Recording] = []
    trial_no = 0
    for run_idx, (run, x) in enumerate(zip(runs, data)):
        fs = float(run.fs)
        if x.shape[1] != len(EEG_NAMES) + len(EOG_NAMES):
            raise ValueError(f"{Path(path).name} run {run_idx}: expected 25 channels, got {x.shape[1]}")
        info = mne.create_info(EEG_NAMES + EOG_NAMES, fs, ["eeg"] * 22 + ["eog"] * 3)
        raw = mne.io.RawArray(x.T * 1e-6, info, verbose="ERROR")  # stored in microvolts
        raw.set_montage(montage_1005(), verbose="ERROR")
        duration = x.shape[0] / fs

        rows, notes = [], {}
        if is_cal[run_idx]:
            kind, label = cal_labels[cal_idx.index(run_idx)]
            rows.append(dict(onset_s=0.0, duration_s=duration, kind=kind, label=label,
                             trial=-1, cue_s=np.nan, flag=0))
            notes = dict(
                label=label, labelled_by="signal" if len(cal_idx) == 3 else "run count",
                alpha_poz=round(stats[run_idx][0], 3), eog_rms_uv=round(stats[run_idx][1], 2),
                trial_runs_alpha_poz=round(trial_alpha, 3), warnings=warnings,
            )
        else:
            starts = (np.atleast_1d(run.trial).astype(int) - 1) / fs  # 1-based samples
            y = np.atleast_1d(run.y).astype(int)
            classes = _class_names(run)
            flags = np.atleast_1d(getattr(run, "artifacts", np.zeros(len(y)))).astype(int)
            if len(flags) != len(y):
                flags = np.zeros(len(y), dtype=int)
            for i, t0 in enumerate(starts):
                nxt = starts[i + 1] if i + 1 < len(starts) else duration
                cue = t0 + FIXATION_S
                end = min(cue + IMAGERY_S, duration)
                common = dict(trial=trial_no, flag=int(flags[i]))
                rows.append(dict(onset_s=t0, duration_s=FIXATION_S, kind="fixation",
                                 label="", cue_s=np.nan, **common))
                rows.append(dict(onset_s=cue, duration_s=end - cue, kind="imagery",
                                 label=classes[y[i] - 1], cue_s=cue, **common))
                if nxt > end:
                    rows.append(dict(onset_s=end, duration_s=nxt - end, kind="break",
                                     label="", cue_s=np.nan, **common))
                trial_no += 1

        recordings.append(Recording(
            dataset=NAME, subject=f"{subject:03d}", session=session, run=f"{run_idx:02d}",
            raw=raw, segments=make_segments(rows), line_freq=line_freq, notes=notes,
        ))
    return recordings


def iter_sessions(subject: int, cfg):
    """Yield (session name, recordings) for one subject."""
    ds = cfg.datasets[NAME]
    paths = session_files(subject, ds.raw_dir, Path(cfg.download_dir) / NAME)
    for session, path in paths.items():
        yield session, load_session(path, subject, session, ds.line_freq)
