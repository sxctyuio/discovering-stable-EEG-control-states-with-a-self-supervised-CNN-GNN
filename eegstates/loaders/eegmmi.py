"""PhysioNet EEG Motor Movement/Imagery dataset (eegmmidb).

109 subjects, 64 channels, 160 Hz (subject 88 is 128 Hz; everything is
resampled downstream, so it is kept). One recording day per subject, 14 runs:

    1        baseline, eyes open
    2        baseline, eyes closed
    3 7 11   executed:  T1 left fist,  T2 right fist
    4 8 12   imagined:  T1 left fist,  T2 right fist
    5 9 13   executed:  T1 both fists, T2 both feet
    6 10 14  imagined:  T1 both fists, T2 both feet

In task runs T0 marks rest and T1/T2 mark the cued action; the annotation
onset is the cue.
"""

from __future__ import annotations

import logging
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci

from ..montage import montage_1005
from ..recording import Recording, make_segments

log = logging.getLogger(__name__)

NAME = "eegmmi"
ALL_SUBJECTS = list(range(1, 110))
ALL_RUNS = list(range(1, 15))
SESSION = "1"

BASELINE = {1: "eyes_open", 2: "eyes_closed"}
_FISTS = {"T1": "left_fist", "T2": "right_fist"}
_BOTH = {"T1": "both_fists", "T2": "both_feet"}
TASK_RUNS: dict[int, tuple[str, dict[str, str]]] = {}
for _r in (3, 7, 11):
    TASK_RUNS[_r] = ("movement", _FISTS)
for _r in (4, 8, 12):
    TASK_RUNS[_r] = ("imagery", _FISTS)
for _r in (5, 9, 13):
    TASK_RUNS[_r] = ("movement", _BOTH)
for _r in (6, 10, 14):
    TASK_RUNS[_r] = ("imagery", _BOTH)


def run_files(subject: int, runs: list[int], raw_dir: str | None = None) -> dict[int, Path]:
    """EDF path per run. raw_dir uses PhysioNet's own layout: S001/S001R03.edf."""
    if raw_dir is not None:
        paths = {r: Path(raw_dir) / f"S{subject:03d}" / f"S{subject:03d}R{r:02d}.edf" for r in runs}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing PhysioNet files: {missing[:3]} ...")
        return paths
    files = eegbci.load_data(subject, runs, update_path=False, verbose="ERROR")
    return {r: Path(f) for r, f in zip(runs, files)}


def recording_from_raw(raw: mne.io.BaseRaw, subject: int, run: int, line_freq: float = 60.0) -> Recording:
    """Turn one run (already loaded, channels standardized) into a Recording."""
    duration = raw.n_times / raw.info["sfreq"]
    rows = []
    if run in BASELINE:
        rows.append(dict(onset_s=0.0, duration_s=duration, kind="rest", label=BASELINE[run],
                         trial=-1, cue_s=np.nan, flag=0))
    else:
        kind, labels = TASK_RUNS[run]
        ann = raw.annotations
        onsets = np.asarray(ann.onset, dtype=float)
        durs = np.asarray(ann.duration, dtype=float)
        trial = 0
        for i, desc in enumerate(ann.description):
            desc = str(desc)
            if desc not in ("T0", "T1", "T2"):
                continue
            onset = onsets[i]
            nxt = onsets[i + 1] if i + 1 < len(onsets) else duration
            dur = durs[i] if durs[i] > 0 else nxt - onset
            dur = min(dur, duration - onset)
            if desc == "T0":
                rows.append(dict(onset_s=onset, duration_s=dur, kind="rest", label="rest",
                                 trial=-1, cue_s=np.nan, flag=0))
            else:
                # Trial numbers are unique within the session: run * 100 + index.
                rows.append(dict(onset_s=onset, duration_s=dur, kind=kind, label=labels[desc],
                                 trial=run * 100 + trial, cue_s=onset, flag=0))
                trial += 1
        if not rows:
            log.warning("subject %d run %d: no T0/T1/T2 annotations found", subject, run)
    return Recording(
        dataset=NAME, subject=f"{subject:03d}", session=SESSION, run=f"{run:02d}",
        raw=raw, segments=make_segments(rows), line_freq=line_freq,
    )


def load_run(path: str | Path, subject: int, run: int, line_freq: float = 60.0) -> Recording:
    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    eegbci.standardize(raw)  # "Fc5." -> "FC5" and so on
    raw.set_montage(montage_1005(), verbose="ERROR")
    return recording_from_raw(raw, subject, run, line_freq)


def iter_sessions(subject: int, cfg):
    """Yield (session name, recordings) for one subject: a single session."""
    ds = cfg.datasets[NAME]
    paths = run_files(subject, ALL_RUNS, ds.raw_dir)
    yield SESSION, [load_run(paths[r], subject, r, ds.line_freq) for r in ALL_RUNS]
