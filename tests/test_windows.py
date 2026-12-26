import numpy as np

from eegstates.config import WindowCfg
from eegstates.recording import make_segments
from eegstates.windows import window_table


def _segments():
    # fixation 0-2, imagery 2-6 (cue at 2), break 6-8, fixation 8-10, artifact 10-14
    return make_segments([
        dict(onset_s=0, duration_s=2, kind="fixation", label="", trial=0, cue_s=np.nan, flag=1),
        dict(onset_s=2, duration_s=4, kind="imagery", label="feet", trial=0, cue_s=2.0, flag=1),
        dict(onset_s=6, duration_s=2, kind="break", label="", trial=0, cue_s=np.nan, flag=1),
        dict(onset_s=8, duration_s=2, kind="fixation", label="", trial=1, cue_s=np.nan, flag=0),
        dict(onset_s=10, duration_s=4, kind="artifact", label="jaw_clench", trial=1, cue_s=10.0, flag=0),
    ])


def test_window_labels():
    w = window_table(_segments(), 14.0, WindowCfg(length_s=2.0, step_s=0.5, post_cue_s=1.0))
    w = w.set_index("start_s")
    assert len(w) == 25 and w.index[-1] == 12.0

    assert w.loc[0.0, ["kind", "pure", "task_free", "post_cue"]].tolist() == ["fixation", True, True, False]
    # straddles the cue: mostly imagery, not pure, inside the post-cue second
    assert w.loc[1.5, ["kind", "pure", "task_free", "post_cue"]].tolist() == ["imagery", False, False, True]
    assert w.loc[2.5, ["kind", "label", "pure", "post_cue"]].tolist() == ["imagery", "feet", True, True]
    # first imagery window that clears the post-cue second
    assert w.loc[3.0, ["pure", "post_cue", "t_from_cue", "trial", "flag"]].tolist() == [True, False, 1.0, 0, 1]
    assert w.loc[4.0, "pure"] and not w.loc[4.5, "pure"]
    # break + next fixation: no single segment, but task-free rest
    assert w.loc[7.0, ["pure", "task_free"]].tolist() == [False, True]
    assert w.loc[11.0, ["kind", "label", "task_free"]].tolist() == ["artifact", "jaw_clench", False]


def test_empty_and_short_runs():
    cfg = WindowCfg()
    assert len(window_table(_segments(), 1.5, cfg)) == 0
    w = window_table(make_segments([]), 5.0, cfg)
    assert (w["kind"] == "none").all() and w["task_free"].all()
