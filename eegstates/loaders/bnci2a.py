"""BCI Competition IV dataset 2a (BNCI 2014-001), read from the .mat release.

Each subject has two files, A0xT.mat and A0xE.mat, one per recording day.
A file holds a list of runs. Runs without trials are the EOG calibration block
that opens each session (eyes open, eyes closed, eye movements); MOABB's own
loader drops those, which is why this module reads the .mat files directly:
the eyes-open run feeds the rest model and the eye-movement run is the known
positive for the artifact veto.

Trial timing, from the dataset description:
    0 s  fixation cross and beep
    2 s  cue (the imagery class)
    6 s  end of imagery, break until the next trial
"""

from __future__ import annotations

import logging
from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat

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


def session_files(subject: int, raw_dir: str | None = None) -> dict[str, Path]:
    """Paths of the T and E files, downloading them through MOABB if needed."""
    names = {s: f"A{subject:02d}{s}.mat" for s in SESSIONS}
    if raw_dir is not None:
        paths = {s: Path(raw_dir) / n for s, n in names.items()}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing BCI IV 2a files: {missing}")
        return paths
    try:
        from moabb.datasets import BNCI2014_001
    except ImportError as err:  # pragma: no cover - depends on the install
        raise ImportError(
            "Downloading BCI IV 2a needs MOABB (pip install moabb). "
            "Or download A0xT.mat / A0xE.mat yourself and set datasets.bnci2a.raw_dir."
        ) from err
    found = [Path(p) for p in BNCI2014_001().data_path(subject)]
    paths = {}
    for s, n in names.items():
        match = [p for p in found if p.name == n]
        if not match:
            raise FileNotFoundError(f"MOABB did not return {n} (got {found})")
        paths[s] = match[0]
    return paths


def _eog_run_labels(n_eog_runs: int) -> list[tuple[str, str]]:
    """(kind, label) for the trial-free runs, in file order."""
    if n_eog_runs == 3:
        return [("rest", "eyes_open"), ("rest", "eyes_closed"), ("artifact", "eye_movements")]
    if n_eog_runs == 1:
        # The dataset description says A04T's EOG block holds only eye movements.
        return [("artifact", "eye_movements")]
    return [("none", "eog_unknown")] * n_eog_runs


def _class_names(run) -> list[str]:
    names = [str(c).strip().lower().replace(" ", "_") for c in np.atleast_1d(run.classes)]
    return names if len(names) == 4 else FALLBACK_CLASSES


def load_session(path: str | Path, subject: int, session: str, line_freq: float = 50.0) -> list[Recording]:
    """Every run in one .mat file as a Recording, EOG runs included."""
    mat = loadmat(str(path), struct_as_record=False, squeeze_me=True)
    runs = list(np.atleast_1d(mat["data"]))
    is_eog = [np.size(r.trial) == 0 for r in runs]
    eog_labels = iter(_eog_run_labels(sum(is_eog)))
    if sum(is_eog) not in (1, 3):
        log.warning(
            "%s: found %d runs without trials, expected 3 (or 1); labelled eog_unknown",
            Path(path).name, sum(is_eog),
        )

    recordings: list[Recording] = []
    trial_no = 0
    for run_idx, run in enumerate(runs):
        fs = float(run.fs)
        x = np.asarray(run.X, dtype=float)
        if x.shape[1] != len(EEG_NAMES) + len(EOG_NAMES):
            raise ValueError(f"{Path(path).name} run {run_idx}: expected 25 channels, got {x.shape[1]}")
        info = mne.create_info(EEG_NAMES + EOG_NAMES, fs, ["eeg"] * 22 + ["eog"] * 3)
        raw = mne.io.RawArray(x.T * 1e-6, info, verbose="ERROR")  # stored in microvolts
        raw.set_montage(montage_1005(), verbose="ERROR")
        duration = x.shape[0] / fs

        rows = []
        if is_eog[run_idx]:
            kind, label = next(eog_labels)
            rows.append(dict(onset_s=0.0, duration_s=duration, kind=kind, label=label,
                             trial=-1, cue_s=np.nan, flag=0))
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
            raw=raw, segments=make_segments(rows), line_freq=line_freq,
        ))
    return recordings


def iter_sessions(subject: int, cfg):
    """Yield (session name, recordings) for one subject."""
    ds = cfg.datasets[NAME]
    for session, path in session_files(subject, ds.raw_dir).items():
        yield session, load_session(path, subject, session, ds.line_freq)
