"""Is the time between trials really rest, and does the signal drift?

Discovery calls a cluster a state when it is rare in rest. In a cued
recording most rest is the few seconds between one task and the next. Two
things could make that a poor stand-in for rest, and this measures both, on
discovery's own clusters. It uses the class labels, for scoring only.

Lingering. If a task's pattern outlasts the task, rest windows right after a
trial will fall into the cluster of that trial's class. For the rest windows
between trials, grouped by how long after the task they start:

  after    agreement between the window's cluster and the class of the trial
           just before it
  before   the same against the class of the trial that comes next. Classes
           come in random order, so nothing can know the next one: this is the
           chance level, and `after` should be read against it.

Agreement is adjusted mutual information (0 = none). The `task` row is the same
measure for the task windows and their own class: the most there is to linger.

Drift. If the signal changes over a session, clusters follow the clock and a
cluster can be missing from the calibration run just because that run came
first. `drift` is the agreement between a window's cluster and the run it is
in, for task windows and for rest windows between trials. Classes are spread
evenly over runs, so for task windows this should be 0 without drift.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score

from .baselines import sessions_of, subjects_with_role
from .discovery import TASK_KINDS, DiscoveryConfig, fit_model, load_session
from .store import WindowStore

DELAY_STEP_S = 0.5


def neighbours(windows: pd.DataFrame, segments: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For every window: seconds from the end of the last task before it to its
    start (`delay_s`), that task's label (`after`) and the next task's label
    (`before`). NaN / "" where there is none in the same run."""
    delay = np.full(len(windows), np.nan)
    after = np.full(len(windows), "", dtype=object)
    before = np.full(len(windows), "", dtype=object)
    runs = windows["run"].astype(str).to_numpy()
    start = windows["start_s"].to_numpy()
    for run, seg in segments.items():
        task = seg[seg["kind"].isin(TASK_KINDS) & (seg["trial"] >= 0)].sort_values("onset_s")
        if task.empty:
            continue
        onset = task["onset_s"].to_numpy()
        end = onset + task["duration_s"].to_numpy()
        label = task["label"].astype(str).to_numpy()
        idx = np.flatnonzero(runs == run)
        last = np.searchsorted(end, start[idx] + 1e-9, side="right") - 1      # last task ended by then
        nxt = np.searchsorted(onset, start[idx] - 1e-9, side="left")           # first task starting after
        has_last, has_next = last >= 0, nxt < len(onset)
        delay[idx[has_last]] = start[idx[has_last]] - end[last[has_last]]
        after[idx[has_last]] = label[last[has_last]]
        before[idx[has_next]] = label[nxt[has_next]]
    return pd.DataFrame(dict(delay_s=delay, after=after, before=before), index=windows.index)


def _ami(a, b) -> float:
    if len(a) < 30 or len(set(a)) < 2 or len(set(b)) < 2:
        return float("nan")
    return float(adjusted_mutual_info_score(a, b))


def lingering_table(cluster: np.ndarray, delay: np.ndarray, after: np.ndarray, before: np.ndarray) -> pd.DataFrame:
    """One row per delay: agreement of the cluster with the trial before and with
    the trial after, over the windows given (rest windows between trials)."""
    rows = []
    ok = ~np.isnan(delay) & (after != "") & (before != "")
    bins = np.round(delay / DELAY_STEP_S) * DELAY_STEP_S
    for d in sorted(set(bins[ok])):
        m = ok & (bins == d)
        rows.append(dict(delay_s=float(d), n=int(m.sum()), after=_ami(after[m], cluster[m]),
                         before=_ami(before[m], cluster[m])))
    rows.append(dict(delay_s=np.nan, n=int(ok.sum()), after=_ami(after[ok], cluster[ok]),
                     before=_ami(before[ok], cluster[ok])))
    return pd.DataFrame(rows)


def rest_check_subject(store: WindowStore, subject: str, cfg: DiscoveryConfig | None = None) -> tuple[pd.DataFrame, dict]:
    """(lingering by delay, one summary row) for a subject's first session."""
    cfg = cfg or DiscoveryConfig()
    first, _ = sessions_of(store, subject)
    s = load_session(store, subject, first, recentre=cfg.recentre, rest_source=cfg.rest_source)
    raw = fit_model(s, cfg).apply(s).raw
    w = s.windows
    folder = store.dir / f"sub-{subject}" / f"ses-{first}"
    segments = {str(run): pd.read_csv(folder / f"run-{run}_segments.csv", keep_default_na=False,
                                      na_values={"cue_s": [""]})
                for run in sorted(set(w["run"].astype(str)))}
    near = neighbours(w, segments)
    between = s.idle & ~s.rest_block & s.use
    table = lingering_table(raw[between], near["delay_s"].to_numpy()[between],
                            near["after"].to_numpy()[between], near["before"].to_numpy()[between])
    table.insert(0, "subject", subject)

    runs = w["run"].astype(str).to_numpy()
    labels = w["label"].astype(str).to_numpy()
    overall = table[table["delay_s"].isna()].iloc[0]
    summary = dict(subject=subject, task=_ami(labels[s.task], raw[s.task]),
                   after=overall["after"], before=overall["before"],
                   drift_task=_ami(runs[s.task], raw[s.task]), drift_rest=_ami(runs[between], raw[between]),
                   n_rest_between=int(between.sum()))
    return table, summary


def run_rest_check(out_dir: str, dataset: str, role: str = "train", subjects: list[str] | None = None,
                   results_dir: str = "results/rest_check",
                   cfg: DiscoveryConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    store = WindowStore(out_dir, dataset)
    explicit = bool(subjects)
    subjects = subjects or subjects_with_role(store, role)
    if not subjects:
        raise ValueError(f"no '{role}' subjects in {dataset}; has prep been run?")
    tables, summaries = [], []
    for subject in subjects:
        t, row = rest_check_subject(store, subject, cfg)
        tables.append(t)
        summaries.append(row)
    by_delay, summary = pd.concat(tables, ignore_index=True), pd.DataFrame(summaries)
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset}_{'subset' if explicit else role}"
    by_delay.to_csv(path / f"{tag}_by_delay.csv", index=False)
    summary.to_csv(path / f"{tag}.csv", index=False)
    return by_delay, summary
