import copy
import json

import mne
import numpy as np

from eegstates import discovery
from eegstates.cli import prep
from eegstates.eog import fit_eog_regression
from eegstates.loaders import sim
from eegstates.loaders.bnci2a import EEG_NAMES, EOG_NAMES
from eegstates.preprocess import session_dir
from eegstates.recording import Recording, make_segments
from eegstates.store import WindowStore

FS = 250.0


def _recording(run, seconds, label, trial, eye_uv, leak, rng, rhythm_uv=0.0):
    """Six EEG channels with brain noise, three eye channels, and a known leak."""
    n = int(seconds * FS)
    t = np.arange(n) / FS
    brain = 5.0 * rng.standard_normal((6, n))
    brain[2] += rhythm_uv * np.sin(2 * np.pi * 11.0 * t)
    gaze = np.sign(np.sin(2 * np.pi * 0.7 * t))
    blink = (np.sin(2 * np.pi * 0.25 * t) > 0.95).astype(float)
    eog = eye_uv * np.stack([blink - gaze, 1.2 * blink, blink + gaze]) + 2.0 * rng.standard_normal((3, n))
    data = np.vstack([brain + leak @ eog, eog]) * 1e-6
    info = mne.create_info(EEG_NAMES[:6] + EOG_NAMES, FS, ["eeg"] * 6 + ["eog"] * 3)
    kind = "artifact" if label == "eye_movements" else "imagery"
    rows = [dict(onset_s=0.0, duration_s=seconds, kind=kind, label=label, trial=trial, cue_s=np.nan, flag=0)]
    return Recording("toy", "001", "1", run, mne.io.RawArray(data, info, verbose="ERROR"),
                     make_segments(rows), 50.0), brain


def test_regression_recovers_the_leak_and_leaves_a_rhythm_alone():
    rng = np.random.default_rng(0)
    leak = rng.uniform(-0.2, 0.2, (6, 3))
    calibration, _ = _recording("00", 40.0, "eye_movements", -1, 150.0, leak, rng)
    task, brain = _recording("01", 40.0, "left_hand", 0, 60.0, leak, rng, rhythm_uv=10.0)

    fit = fit_eog_regression([calibration, task])
    assert fit.runs == ["00"] and fit.source == "calibration" and abs(fit.seconds - 40.0) < 0.1
    assert fit.coef.shape == (6, 3)
    assert np.median(fit.explained) > 0.5     # the calibration run is mostly eyes

    x = task.raw.get_data() * 1e6
    clean = x[:6] - fit.coef @ x[6:]
    assert np.abs(clean - brain).std() < 0.2 * brain.std()      # the leak is gone ...
    spectrum = np.abs(np.fft.rfft(clean[2]))                    # ... the 11 Hz rhythm is not
    assert abs(np.fft.rfftfreq(clean.shape[1], 1 / FS)[spectrum.argmax()] - 11.0) < 0.1


def test_without_a_calibration_run_every_run_is_used():
    rng = np.random.default_rng(1)
    leak = rng.uniform(-0.2, 0.2, (6, 3))
    task, brain = _recording("01", 40.0, "left_hand", 0, 100.0, leak, rng)
    fit = fit_eog_regression([task])
    assert fit.source == "all runs"
    x = task.raw.get_data() * 1e6
    assert np.abs(x[:6] - fit.coef @ x[6:] - brain).std() < 0.2 * brain.std()


def test_pipeline_with_eye_removal(cfg, tmp_path):
    assert prep("sim", cfg) == 0
    clean_cfg = copy.deepcopy(cfg)
    clean_cfg.eog_regression = True
    assert prep("sim", clean_cfg) == 1        # same folder: refused, nothing overwritten
    clean_cfg.out_dir = str(tmp_path / "clean")
    assert prep("sim", clean_cfg) == 0

    plain = session_dir(cfg.out_dir, "sim", "001", "1")
    clean = session_dir(clean_cfg.out_dir, "sim", "001", "1")
    assert json.loads((plain / "meta.json").read_text())["eog_regression"] is None
    report = json.loads((clean / "meta.json").read_text())["eog_regression"]
    assert report["fit_on"] == "calibration" and report["fit_runs"] == ["01"]
    assert np.array(report["coef"]).shape == (22, 3)
    fz = EEG_NAMES.index("Fz")
    assert report["corr_after"][fz] < 0.5 * report["corr_before"][fz]

    a, b = np.load(plain / "run-02_wide.npy"), np.load(clean / "run-02_wide.npy")
    assert np.array_equal(a[22:], b[22:])     # the eye channels are kept as they were
    assert not np.allclose(a[:22], b[:22])
    assert np.load(plain / "run-02_enc.npy").shape == np.load(clean / "run-02_enc.npy").shape

    dcfg = discovery.DiscoveryConfig()
    s_plain = discovery.load_session(WindowStore(cfg.out_dir, "sim"), "001", "1")
    s_clean = discovery.load_session(WindowStore(clean_cfg.out_dir, "sim"), "001", "1")
    assert s_clean.eye_cleaned and not s_plain.eye_cleaned
    # what was subtracted can be rebuilt per window, and is largest in the eye-movement run
    assert s_plain.leak_power is None and s_clean.leak_power.shape == s_clean.bandpower.shape
    eye_run = (s_clean.windows["label"] == "eye_movements").to_numpy() & (s_clean.windows["trial"] < 0).to_numpy()
    theta = slice(0, len(EEG_NAMES))           # saccades leak sideways, so look for the worst channel
    gain = s_clean.leak_power[eye_run, theta].mean(axis=0) - s_clean.leak_power[s_clean.rest, theta].mean(axis=0)
    assert gain.max() > 1.0
    assert s_clean.eye_columns.sum() == 10 and not s_clean.eye_columns[-6:].any()
    # the eye channels may veto a state on plain data, and only report on cleaned data
    assert discovery.eye_counts(s_plain, dcfg) and not discovery.eye_counts(s_clean, dcfg)
    assert discovery.eye_counts(s_clean, discovery.DiscoveryConfig(eye_veto="on"))
    assert not discovery.eye_counts(s_plain, discovery.DiscoveryConfig(eye_veto="off"))


def test_eye_leak_can_be_made_stronger_and_cleaning_left_incomplete(cfg, tmp_path):
    def session(gain):
        c = copy.deepcopy(cfg)
        c.sim.eye_leak_gain = gain
        return sim.simulate_session(sim.build_subject(1, c), 0, c)[1]        # the eye-movement run

    weak, strong = session(1.0).raw.get_data() * 1e6, session(4.0).raw.get_data() * 1e6
    assert np.corrcoef(weak[22:].ravel(), strong[22:].ravel())[0, 1] > 0.99        # the eyes do the same thing
    fc3 = EEG_NAMES.index("FC3")
    assert strong[fc3].std() > 1.5 * weak[fc3].std()                         # more of it reaches the EEG

    full, half = copy.deepcopy(cfg), copy.deepcopy(cfg)
    for c, name, scale in ((full, "full", 1.0), (half, "half", 0.5)):
        c.eog_regression, c.eog_regression_scale = True, scale
        c.sim.eye_leak_gain, c.out_dir = 4.0, str(tmp_path / name)
        assert prep("sim", c, subjects=[1]) == 0
    r_full = json.loads((session_dir(full.out_dir, "sim", "001", "1") / "meta.json").read_text())["eog_regression"]
    r_half = json.loads((session_dir(half.out_dir, "sim", "001", "1") / "meta.json").read_text())["eog_regression"]
    assert r_full["scale"] == 1.0 and r_half["scale"] == 0.5
    assert np.allclose(np.array(r_half["coef"]), 0.5 * np.array(r_full["coef"]), atol=2e-5)
    # half-cleaned data still follows the eye channels; fully cleaned data does not
    assert r_half["corr_after"][fc3] > 1.5 * r_full["corr_after"][fc3]


def test_blinks_can_be_held_back_during_the_task(cfg):
    def blink_level(ratio):
        c = copy.deepcopy(cfg)
        c.sim.trials_per_class, c.sim.blink_task_ratio = 6, ratio
        rec = sim.simulate_session(sim.build_subject(1, c), 0, c)[2]       # the task run
        middle = rec.raw.get_data(picks="EOG2")[0] * 1e6                    # blinks only, no saccades
        fs, inside, after = rec.raw.info["sfreq"], [], []
        for row in rec.segments[rec.segments["kind"] == "imagery"].itertuples():
            end = row.onset_s + row.duration_s
            inside.append(np.abs(middle[int(row.onset_s * fs): int(end * fs)]).mean())
            after.append(np.abs(middle[int(end * fs): int((end + 2.0) * fs)]).mean())
        return np.mean(inside), np.mean(after)

    in_free, after_free = blink_level(1.0)
    in_held, after_held = blink_level(0.0)
    assert in_held < 0.5 * in_free            # no blinks while the task is on
    assert after_held > 1.5 * after_free      # and one right after it
