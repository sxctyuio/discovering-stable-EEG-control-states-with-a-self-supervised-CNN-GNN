"""The common shape every loader returns: one continuous run plus its segments."""

from __future__ import annotations

from dataclasses import dataclass, field

import mne
import pandas as pd

# kind is one of:
#   rest      explicit rest (label: eyes_open, eyes_closed, rest)
#   fixation  waiting for a cue
#   imagery   cued mental task (label: the class). Simulated cortical states too.
#   movement  cued executed movement (PhysioNet only)
#   break     gap between trials
#   artifact  known non-brain activity (label: eye_movements, jaw_clench, ...)
# Time not covered by any segment is reported as kind "none".
SEGMENT_COLUMNS = ["onset_s", "duration_s", "kind", "label", "trial", "cue_s", "flag"]


def make_segments(rows: list[dict]) -> pd.DataFrame:
    """Rows -> a sorted segment table with every column present.

    trial  running trial number within the session, -1 if not a trial
    cue_s  when the cue for this segment appeared, NaN if there was none
    flag   1 if the dataset's own annotators marked the trial as contaminated
    """
    df = pd.DataFrame(rows, columns=SEGMENT_COLUMNS)
    df["label"] = df["label"].fillna("").astype(str)
    df["kind"] = df["kind"].astype(str)
    df["trial"] = df["trial"].fillna(-1).astype(int)
    df["flag"] = df["flag"].fillna(0).astype(int)
    df["cue_s"] = df["cue_s"].astype(float)
    return df.sort_values("onset_s", kind="stable").reset_index(drop=True)


@dataclass
class Recording:
    dataset: str
    subject: str           # zero-padded, e.g. "003"
    session: str           # e.g. "T", "E", "1"
    run: str               # zero-padded, e.g. "04"
    raw: mne.io.BaseRaw    # EEG (+ optional EOG) channels in volts, montage set
    segments: pd.DataFrame
    line_freq: float
    notes: dict = field(default_factory=dict)   # loader decisions, saved to meta.json

    @property
    def duration_s(self) -> float:
        return self.raw.n_times / self.raw.info["sfreq"]
