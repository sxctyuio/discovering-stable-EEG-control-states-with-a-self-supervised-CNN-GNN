import mne
import numpy as np
from scipy.io import savemat

from eegstates.loaders import bnci2a, eegmmi
from eegstates.montage import montage_1005
from eegstates.preprocess import preprocess_session
from eegstates.store import WindowStore, read_windows


def _fake_2a_file(path, rng, fs=250, n_eog_runs=3, n_trial_runs=2, n_trials=4):
    """A .mat with the layout of the BNCI 2014-001 release (A0xT.mat)."""
    classes = np.array(["left hand", "right hand", "feet", "tongue"], dtype=object)
    runs = np.empty((1, n_eog_runs + n_trial_runs), dtype=object)
    for i in range(n_eog_runs):
        runs[0, i] = dict(X=rng.standard_normal((30 * fs, 25)) * 10, trial=np.zeros((0, 1)),
                          y=np.zeros((0, 1)), fs=fs, classes=classes, artifacts=np.zeros((0, 1)),
                          gender="male", age=25)
    for i in range(n_trial_runs):
        starts = 1 + (2 + 8 * np.arange(n_trials)) * fs          # 1-based samples
        runs[0, n_eog_runs + i] = dict(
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
    assert abs(recs[0].raw.get_data().std() - 10e-6) < 1e-6          # microvolts -> volts
    kinds = [(r.segments.kind[0], r.segments.label[0]) for r in recs[:3]]
    assert kinds == [("rest", "eyes_open"), ("rest", "eyes_closed"), ("artifact", "eye_movements")]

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


def test_bnci2a_single_eog_run(tmp_path):
    path = tmp_path / "A04T.mat"
    _fake_2a_file(path, np.random.default_rng(1), n_eog_runs=1, n_trial_runs=1)
    recs = bnci2a.load_session(path, 4, "T")
    assert (recs[0].segments.kind[0], recs[0].segments.label[0]) == ("artifact", "eye_movements")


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
