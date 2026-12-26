"""Sliding-window index: where each window starts and what was happening in it."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import WindowCfg

WINDOW_COLUMNS = ["start_s", "kind", "label", "trial", "pure", "task_free", "post_cue",
                  "t_from_cue", "flag"]
TASK_KINDS = ("imagery", "movement", "artifact")


def window_table(segments: pd.DataFrame, duration_s: float, cfg: WindowCfg) -> pd.DataFrame:
    """One row per window of one run.

    kind, label, trial, flag  taken from the segment the window overlaps most
    pure        the window lies entirely inside that one segment
    task_free   the window touches no imagery, movement or artifact segment.
                This is the rest criterion: in BCI IV 2a the fixation period is
                exactly one window long, so "pure fixation" windows are rare,
                but break + next fixation gives about 4 s of task-free time.
    post_cue    the window touches the first `post_cue_s` seconds after a cue
    t_from_cue  window start minus that segment's cue time (NaN if no cue)

    Discovery should use rows with pure and not post_cue; the rest model
    should use rows with task_free.
    """
    length, eps = cfg.length_s, 1e-9
    starts = np.arange(0.0, duration_s - length + eps, cfg.step_s)
    n = len(starts)
    out = pd.DataFrame(dict(
        start_s=np.round(starts, 6), kind="none", label="", trial=-1,
        pure=False, task_free=True, post_cue=False, t_from_cue=np.nan, flag=0,
    ))
    if n == 0 or len(segments) == 0:
        return out[WINDOW_COLUMNS]

    ends = starts + length
    seg_on = segments["onset_s"].to_numpy(float)
    seg_off = seg_on + segments["duration_s"].to_numpy(float)
    overlap = np.clip(np.minimum(ends[:, None], seg_off[None]) - np.maximum(starts[:, None], seg_on[None]), 0, None)
    best = overlap.argmax(axis=1)
    best_overlap = overlap[np.arange(n), best]
    hit = best_overlap > eps

    cue = segments["cue_s"].to_numpy(float)
    out.loc[hit, "kind"] = segments["kind"].to_numpy()[best[hit]]
    out.loc[hit, "label"] = segments["label"].to_numpy()[best[hit]]
    out.loc[hit, "trial"] = segments["trial"].to_numpy()[best[hit]]
    out.loc[hit, "flag"] = segments["flag"].to_numpy()[best[hit]]
    out["pure"] = best_overlap >= length - 1e-6
    out.loc[hit, "t_from_cue"] = np.round(starts[hit] - cue[best[hit]], 6)

    is_task = segments["kind"].isin(TASK_KINDS).to_numpy()
    out["task_free"] = ~(overlap[:, is_task] > eps).any(axis=1)

    cued = ~np.isnan(cue)
    if cued.any():
        c = cue[cued]
        touch = (starts[:, None] < c[None] + cfg.post_cue_s - eps) & (ends[:, None] > c[None] + eps)
        out["post_cue"] = touch.any(axis=1)
    return out[WINDOW_COLUMNS]
