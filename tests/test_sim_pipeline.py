import json
from pathlib import Path

import numpy as np
from scipy.signal import welch

from eegstates.cli import main, prep
from eegstates.store import WindowStore


def _band_power(x, sfreq, lo, hi):
    f, p = welch(x, sfreq, nperseg=x.shape[-1], axis=-1)
    return p[..., (f >= lo) & (f <= hi)].mean()


def test_sim_end_to_end(cfg):
    assert prep("sim", cfg) == 0
    root = Path(cfg.out_dir) / "sim"
    enc, wide = WindowStore(cfg.out_dir, "sim"), WindowStore(cfg.out_dir, "sim", copy="wide")
    w = enc.windows

    # shapes, rates, channels
    x, _ = enc[0]
    assert x.shape == (22, 320) and x.dtype == np.float32 and enc.sfreq() == 160.0
    xw, _ = wide[len(wide) - 1]
    assert xw.shape == (25, 500) and wide.sfreq() == 250.0
    assert wide.channels()[-3:] == ["EOG1", "EOG2", "EOG3"]
    assert np.isfinite(enc.batch(range(0, len(enc), 97))).all()

    # splits are by subject; the held-out session is only ever session 2
    assert json.loads((root / "splits.json").read_text()) == {"001": "train", "002": "test"}
    assert set(w[w.subject == "001"].split) == {"train"}
    assert set(w[(w.subject == "002") & (w.session == "1")].split) == {"discover"}
    assert set(w[(w.subject == "002") & (w.session == "2")].split) == {"holdout"}

    # every planted class is present in both sessions, with usable windows
    usable = w[w.pure & ~w.post_cue]
    truth = json.loads((root / "ground_truth.json").read_text())
    planted = truth["cortical_states"] + truth["artifact_classes"]
    counts = usable[usable.label.isin(planted)].groupby(["session", "label"]).size()
    assert len(counts) == 2 * len(planted) and counts.min() >= 4
    assert (usable[usable.kind == "imagery"].t_from_cue >= 1.0).all()
    assert w.task_free.sum() > 50

    # encoder copy is normalized per session: robust scale 1 on the trial run
    run = np.load(root / "sub-001" / "ses-1" / "run-02_enc.npy")
    q25, q75 = np.percentile(run, [25, 75], axis=1)
    assert np.allclose((q75 - q25) / 1.349, 1.0, atol=0.05)


def test_planted_signals_survive_preprocessing(cfg):
    """At 0 dB the planted change is visible at its own electrode and band."""
    cfg.sim.trials_per_class = 6
    assert prep("sim", cfg, subjects=[1]) == 0
    enc, wide = WindowStore(cfg.out_dir, "sim"), WindowStore(cfg.out_dir, "sim", copy="wide")
    truth = json.loads((Path(cfg.out_dir) / "sim" / "ground_truth.json").read_text())
    names = enc.channels()

    def windows(store, query):
        s = store.select(query)
        return s.batch(range(len(s))), s.sfreq()

    rest, sf = windows(enc, "session == '1' and task_free")
    for name, spec in truth["subjects"]["001"]["states"].items():
        task, _ = windows(enc, f"session == '1' and label == '{name}' and pure and not post_cue")
        ch, f0 = names.index(spec["site"]), spec["freq"]
        change_db = 10 * np.log10(_band_power(task[:, ch], sf, f0 - 2, f0 + 2)
                                  / _band_power(rest[:, ch], sf, f0 - 2, f0 + 2))
        if spec["mode"] == "erd":
            assert change_db < -3, (name, change_db)
        else:
            assert change_db > 3, (name, change_db)

    wnames = wide.channels()
    wrest, wsf = windows(wide, "session == '1' and task_free")
    jaw, _ = windows(wide, "session == '1' and label == 'jaw_clench' and pure and not post_cue")
    c5 = wnames.index("C5")
    assert _band_power(jaw[:, c5], wsf, 45, 100) > 3 * _band_power(wrest[:, c5], wsf, 45, 100)

    eyes, _ = windows(wide, "session == '1' and label == 'eye_movements' and pure and not post_cue")
    e1, e3 = wnames.index("EOG1"), wnames.index("EOG3")
    assert (eyes[:, e3] - eyes[:, e1]).std() > 10 * (wrest[:, e3] - wrest[:, e1]).std()


def test_summary_without_data_says_what_to_run(cfg, capsys):
    assert main(["summary", "--dataset", "bnci2a", "--out-dir", cfg.out_dir]) == 1
    assert "prep --dataset bnci2a" in capsys.readouterr().out
