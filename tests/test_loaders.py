import json
from pathlib import Path

import mne
import numpy as np
import pytest
from scipy.io import savemat

from eegstates.loaders import bnci2a, eegmmi
from eegstates.montage import montage_1005
from eegstates.preprocess import preprocess_session
from eegstates.store import WindowStore, read_windows


def _calibration_run(rng, kind, fs, seconds=40):
    """Noise, plus what marks each calibration run: alpha at the back of the
    head with eyes closed, blinks with eyes open, large EOG swings for eye movements."""
    n = seconds * fs
    t = np.arange(n) / fs
    x = rng.standard_normal((n, 25)) * 10
    if kind == "closed":
        x[:, 18:22] += 25 * np.sin(2 * np.pi * 10 * t)[:, None]       # P1 Pz P2 POz
    blink = (np.sin(2 * np.pi * 0.3 * t) > 0.97) * 150.0
    if kind == "open":
        x[:, 22:] += blink[:, None]
    if kind == "move":
        x[:, 22:] += 250 * np.sign(np.sin(2 * np.pi * 0.8 * t))[:, None] * np.array([-1, 0, 1])
    return x


def _fake_2a_file(path, rng, fs=250, calibration=("closed", "open", "move"), n_trial_runs=2, n_trials=4):
    """A .mat with the layout of the BNCI 2014-001 release (A0xT.mat)."""
    classes = np.array(["left hand", "right hand", "feet", "tongue"], dtype=object)
    runs = np.empty((1, len(calibration) + n_trial_runs), dtype=object)
    for i, kind in enumerate(calibration):
        runs[0, i] = dict(X=_calibration_run(rng, kind, fs), trial=np.zeros((0, 1)),
                          y=np.zeros((0, 1)), fs=fs, classes=classes, artifacts=np.zeros((0, 1)),
                          gender="male", age=25)
    for i in range(n_trial_runs):
        starts = 1 + (2 + 8 * np.arange(n_trials)) * fs          # 1-based samples
        runs[0, len(calibration) + i] = dict(
            X=rng.standard_normal(((4 + 8 * n_trials) * fs, 25)) * 10,
            trial=starts.reshape(-1, 1), y=np.array([1, 2, 3, 4]).reshape(-1, 1), fs=fs,
            classes=classes, artifacts=np.array([0, 1, 0, 0]).reshape(-1, 1), gender="male", age=25)
    savemat(path, {"data": runs})


def test_bnci2a_session(tmp_path, cfg):
    path = tmp_path / "A03T.mat"
    _fake_2a_file(path, np.random.default_rng(0))
    recs = bnci2a.load_session(path, 3, "T")

    assert [r.run for r in recs] == ["00", "01", "02", "03", "04"]
    assert recs[0].raw.get_channel_types().count("eog") == 3
    assert abs(recs[3].raw.get_data().std() - 10e-6) < 1e-6          # microvolts -> volts
    kinds = [(r.segments.kind[0], r.segments.label[0]) for r in recs[:3]]
    assert kinds == [("rest", "eyes_closed"), ("rest", "eyes_open"), ("artifact", "eye_movements")]
    assert recs[0].notes["labelled_by"] == "signal" and not recs[0].notes["warnings"]
    assert recs[0].notes["alpha_poz"] > 5 * recs[1].notes["alpha_poz"]
    assert not recs[3].notes

    seg = recs[3].segments
    imagery = seg[seg.kind == "imagery"]
    assert imagery.label.tolist() == ["left_hand", "right_hand", "feet", "tongue"]
    assert imagery.onset_s.tolist() == [4.0, 12.0, 20.0, 28.0]        # trial start + 2 s
    assert (imagery.cue_s == imagery.onset_s).all() and (imagery.duration_s == 4.0).all()
    assert imagery.flag.tolist() == [0, 1, 0, 0]
    assert seg[seg.kind == "fixation"].onset_s.tolist() == [2.0, 10.0, 18.0, 26.0]
    # trial numbers keep counting across the runs of a session
    assert recs[4].segments.trial.min() == 4

    windows = preprocess_session(recs, cfg)
    assert set(windows.kind) >= {"rest", "artifact", "imagery", "fixation", "break"}
    usable = windows[windows.pure & ~windows.post_cue & (windows.kind == "imagery")]
    assert usable.groupby("label").size().to_dict() == {
        "feet": 6, "left_hand": 6, "right_hand": 6, "tongue": 6}     # 3 per trial
    meta = json.loads((Path(cfg.out_dir) / "bnci2a" / "sub-003" / "ses-T" / "meta.json").read_text())
    assert [meta["run_notes"][r]["label"] for r in ("00", "01", "02")] == [
        "eyes_closed", "eyes_open", "eye_movements"]


def test_bnci2a_calibration_labels_follow_the_signal(tmp_path):
    """Whatever order the runs are stored in, the labels land on the right ones."""
    for i, order in enumerate([("open", "closed", "move"), ("move", "open", "closed")]):
        path = tmp_path / f"A0{i + 1}T.mat"
        _fake_2a_file(path, np.random.default_rng(i), calibration=order, n_trial_runs=1)
        labels = [r.segments.label[0] for r in bnci2a.load_session(path, i + 1, "T")[:3]]
        want = {"open": "eyes_open", "closed": "eyes_closed", "move": "eye_movements"}
        assert labels == [want[k] for k in order]


# (alpha at POz, EOG RMS) of calibration runs 00, 01, 02, measured on the real
# files on 2026-12-26. Run 02 is always the eye-movement run; the high-alpha
# run is 00 everywhere except subject 3, session T.
REAL_SESSIONS = {
    "A01E": [(7.0, 15), (2.0, 44), (1.8, 97)],   "A01T": [(6.6, 19), (1.9, 36), (2.0, 76)],
    "A02E": [(2.2, 15), (0.7, 13), (0.8, 98)],   "A02T": [(2.9, 18), (1.1, 22), (0.9, 92)],
    "A03E": [(20.0, 11), (10.8, 11), (3.5, 68)], "A03T": [(9.1, 8), (24.6, 11), (1.3, 68)],
    "A04E": [(8.8, 19), (2.7, 7), (1.8, 119)],
    "A05E": [(1.1, 16), (0.5, 20), (0.6, 97)],   "A05T": [(1.0, 16), (0.5, 21), (0.6, 84)],
    "A06E": [(13.8, 11), (5.3, 20), (2.0, 58)],  "A06T": [(16.9, 11), (6.8, 13), (3.9, 80)],
    "A07E": [(15.9, 16), (1.8, 24), (1.7, 86)],  "A07T": [(7.3, 16), (1.5, 23), (1.1, 85)],
    "A08E": [(55.6, 16), (12.3, 22), (7.8, 81)], "A08T": [(57.0, 16), (9.4, 18), (5.3, 90)],
    "A09E": [(26.9, 33), (16.4, 12), (7.5, 76)], "A09T": [(18.3, 38), (10.5, 17), (6.6, 90)],
}


def test_calibration_rule_on_real_measurements():
    for name, stats in REAL_SESSIONS.items():
        labels, warnings = bnci2a.label_calibration_runs(stats)
        want = ["eyes_closed", "eyes_open", "eye_movements"]
        if name == "A03T":
            want = ["eyes_open", "eyes_closed", "eye_movements"]
        assert [lab for _, lab in labels] == want, name
        assert not warnings, (name, warnings)
    assert bnci2a.label_calibration_runs([(1.4, 99)])[0] == [("artifact", "eye_movements")]   # A04T
    labels, warnings = bnci2a.label_calibration_runs([(5.0, 10), (4.5, 12), (1.0, 20)])
    assert len(warnings) == 2 and labels[2] == ("artifact", "eye_movements")
    assert bnci2a.label_calibration_runs([(1, 1), (1, 1)])[0] == [("none", "eog_unknown")] * 2


def test_bnci2a_single_calibration_run(tmp_path):
    path = tmp_path / "A04T.mat"
    _fake_2a_file(path, np.random.default_rng(1), calibration=("move",), n_trial_runs=1)
    recs = bnci2a.load_session(path, 4, "T")
    assert (recs[0].segments.kind[0], recs[0].segments.label[0]) == ("artifact", "eye_movements")
    assert recs[0].notes["labelled_by"] == "run count"


def test_bnci2a_files_are_cached_and_mirrors_fall_back(tmp_path, monkeypatch):
    source, cache = tmp_path / "server", tmp_path / "raw"
    source.mkdir()
    for s in "TE":
        _fake_2a_file(source / f"A05{s}.mat", np.random.default_rng(5), n_trial_runs=1)
    monkeypatch.setattr(bnci2a, "MIRRORS", [(tmp_path / "down").as_uri() + "/", source.as_uri() + "/"])

    paths = bnci2a.session_files(5, None, cache)                       # first mirror fails
    assert paths == {"T": cache / "A05T.mat", "E": cache / "A05E.mat"}
    assert paths["T"].read_bytes() == (source / "A05T.mat").read_bytes()
    assert not list(cache.glob("*.part"))

    monkeypatch.setattr(bnci2a, "MIRRORS", [])                         # nothing to download from:
    assert bnci2a.session_files(5, None, cache) == paths               # the cached copy is used

    (source / "A06T.mat").write_text("<html>not found</html>")
    monkeypatch.setattr(bnci2a, "MIRRORS", [source.as_uri() + "/"])
    with pytest.raises(ConnectionError, match="not a MATLAB file"):
        bnci2a.session_files(6, None, cache)
    with pytest.raises(FileNotFoundError):
        bnci2a.session_files(7, str(tmp_path / "nowhere"))             # raw_dir never downloads


def _fake_eegmmi_raw(rng, fs=160.0):
    names = ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4", "Pz"]
    raw = mne.io.RawArray(rng.standard_normal((len(names), int(60 * fs))) * 1e-5,
                          mne.create_info(names, fs, "eeg"), verbose="ERROR")
    raw.set_montage(montage_1005())
    onsets = np.arange(0, 60, 4.2)[:14]
    desc = ["T0" if i % 2 == 0 else ("T1" if i % 4 == 1 else "T2") for i in range(len(onsets))]
    raw.set_annotations(mne.Annotations(onsets, 4.2, desc))
    return raw


def test_eegmmi_runs(tmp_path, cfg):
    rng = np.random.default_rng(2)
    rec = eegmmi.recording_from_raw(_fake_eegmmi_raw(rng), 7, 4)
    seg = rec.segments
    assert seg.kind.tolist()[:4] == ["rest", "imagery", "rest", "imagery"]
    assert seg.label.tolist()[:4] == ["rest", "left_fist", "rest", "right_fist"]
    assert seg.cue_s[1] == seg.onset_s[1] and np.isnan(seg.cue_s[0])

    moved = eegmmi.recording_from_raw(_fake_eegmmi_raw(rng), 7, 5).segments
    assert set(moved.kind) == {"rest", "movement"}
    assert set(moved.label) == {"rest", "both_fists", "both_feet"}

    base = eegmmi.recording_from_raw(_fake_eegmmi_raw(rng), 7, 2).segments
    assert base.kind.tolist() == ["rest"] and base.label.tolist() == ["eyes_closed"]

    # 160 Hz in, 160 Hz out, and no wide-band copy for this dataset by default
    preprocess_session([rec], cfg)
    store = WindowStore(cfg.out_dir, "eegmmi",
                        windows=read_windows(f"{cfg.out_dir}/eegmmi/sub-007/ses-1/windows.csv"))
    x, row = store[0]
    assert x.shape == (10, 320) and x.dtype == np.float32
    assert not list((tmp_path / "processed").rglob("*_wide.npy"))
