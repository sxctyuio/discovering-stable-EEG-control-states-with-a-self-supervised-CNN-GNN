import numpy as np
import pandas as pd

from eegstates import restcheck


def test_neighbours_finds_the_task_before_and_after():
    segments = {"03": pd.DataFrame(dict(
        onset_s=[0.0, 2.0, 6.0, 8.0, 10.0, 14.0], duration_s=[2.0, 4.0, 2.0, 2.0, 4.0, 2.0],
        kind=["fixation", "imagery", "break", "fixation", "imagery", "break"],
        label=["", "feet", "", "", "tongue", ""], trial=[0, 0, 0, 1, 1, 1]))}
    windows = pd.DataFrame(dict(run=["03"] * 5 + ["00"], start_s=[0.0, 6.0, 7.5, 3.0, 14.5, 1.0]))
    near = restcheck.neighbours(windows, segments)
    assert np.isnan(near.delay_s[0]) and near.after[0] == "" and near.before[0] == "feet"     # before any task
    assert (near.delay_s[1], near.after[1], near.before[1]) == (0.0, "feet", "tongue")        # right after one
    assert (near.delay_s[2], near.after[2], near.before[2]) == (1.5, "feet", "tongue")
    assert near.before[3] == "tongue"                                                         # inside the first task
    assert (near.delay_s[4], near.after[4], near.before[4]) == (0.5, "tongue", "")            # after the last
    assert np.isnan(near.delay_s[5]) and near.after[5] == ""                                  # a run with no tasks


def test_lingering_shows_as_agreement_with_the_trial_before_only():
    rng = np.random.default_rng(0)
    n = 1200
    classes = np.array(["a", "b", "c", "d"])
    after, before = rng.choice(classes, n), rng.choice(classes, n)
    delay = rng.choice([0.0, 0.5, 2.0], n)
    # The cluster follows the class of the trial before while the delay is short, and nothing later.
    lingers = delay < 1.0
    cluster = np.where(lingers, np.searchsorted(classes, after), rng.integers(0, 4, n))
    table = restcheck.lingering_table(cluster, delay, after, before).set_index("delay_s")
    assert table.loc[0.0, "after"] > 0.9 and table.loc[0.5, "after"] > 0.9
    assert abs(table.loc[2.0, "after"]) < 0.05
    assert table["before"].abs().max() < 0.05                 # the trial after is never known
    overall = table[table.index.isna()].iloc[0]
    assert 0.3 < overall["after"] < 0.9 and overall["n"] == n
