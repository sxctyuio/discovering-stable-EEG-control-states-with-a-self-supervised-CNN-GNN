import copy
import json

import numpy as np
import pandas as pd
import pytest

from eegstates import plant
from eegstates.cli import main, prep
from eegstates.loaders import sim
from eegstates.loaders.bnci2a import EEG_NAMES
from eegstates.preprocess import session_dir
from eegstates.store import WindowStore


def _session(cfg):
    return sim.simulate_session(sim.build_subject(1, cfg), 0, cfg)


def test_planting_adds_each_state_to_its_own_trials(cfg):
    cfg.sim.trials_per_class = 6                 # 24 cued brain trials: 4 for each planted state
    plain, planted = _session(cfg), _session(cfg)
    counts = plant.plant_session(planted, cfg)
    assert counts == {name: 4 for name in plant.PLANTED}

    # calibration runs are untouched; the task run changed
    for a, b in zip(plain[:2], planted[:2]):
        assert np.array_equal(a.raw.get_data(), b.raw.get_data()) and a.segments.equals(b.segments)
    before, after = plain[2], planted[2]
    fs = after.raw.info["sfreq"]
    added = (after.raw.get_data() - before.raw.get_data()) * 1e6
    seg = after.segments
    assert before.segments["label"].map(plant.is_planted).sum() == 0
    assert seg["label"].isin(plant.PLANTED).sum() == 16 and len(seg) == len(before.segments)
    assert (seg.loc[seg["label"].isin(plant.ARTIFACTS), "kind"] == "artifact").all()
    assert (seg.loc[seg["label"].isin(list(plant.BRAIN)), "kind"] == "imagery").all()
    assert after.notes["planted"] == counts

    def span(label, pad=0.0):
        rows = seg[seg["label"] == label]
        mask = np.zeros(added.shape[1], dtype=bool)
        for on, dur in zip(rows["onset_s"], rows["duration_s"]):
            mask[int((on - pad) * fs): int((on + dur + pad) * fs)] = True
        return mask

    def peak_hz(x):
        return np.fft.rfftfreq(len(x), 1 / fs)[np.abs(np.fft.rfft(x)).argmax()]

    # nothing is added outside the planted trials
    anywhere = np.any([span(name, pad=0.5) for name in plant.PLANTED], axis=0)
    assert np.abs(added[:, ~anywhere]).max() < 1e-6

    cz, fz, c6 = EEG_NAMES.index("Cz"), EEG_NAMES.index("Fz"), EEG_NAMES.index("C6")
    beta, theta = added[:, span("planted_beta_Cz")], added[:, span("planted_theta_Fz")]
    assert np.abs(beta[:22]).std(axis=1).argmax() == cz and abs(peak_hz(beta[cz]) - 20.0) < 1.5
    assert np.abs(theta[:22]).std(axis=1).argmax() == fz and abs(peak_hz(theta[fz]) - 6.0) < 1.5
    # a little of the frontal rhythm reaches the eye channels, as real frontal activity does
    assert 0.05 * theta[fz].std() < theta[22].std() < 0.2 * theta[fz].std()

    jaw = added[:, span("planted_jaw")]
    assert jaw[c6].std() > 3 * jaw[cz].std() and peak_hz(jaw[c6]) > 20.0     # at the temples, high frequency
    assert np.abs(jaw[22:]).max() < 1e-6                                    # and not in the eye channels

    eye = added[:, span("planted_eye")]
    assert eye[22:].std() > 20.0                                             # real-sized eye movements ...
    assert eye[:22].std() > 0 and eye[:22].std() < eye[22:].std()            # ... leaking into the EEG

    with pytest.raises(ValueError, match="more than every trial"):
        c = copy.deepcopy(cfg)
        c.plant.share = 0.3
        plant.plant_session(_session(c), c)


def test_prep_with_planted_states(cfg, tmp_path, capsys):
    cfg.sim.trials_per_class = 6
    assert prep("sim", cfg, subjects=[1]) == 0
    planted = copy.deepcopy(cfg)
    planted.plant.enabled = True
    assert prep("sim", planted, subjects=[1]) == 1           # same folder: refused
    assert "planted states" in capsys.readouterr().out
    planted.out_dir = str(tmp_path / "planted")
    assert prep("sim", planted, subjects=[1]) == 0

    w = WindowStore(planted.out_dir, "sim").windows
    labels = set(w["label"])
    assert set(plant.PLANTED) <= labels and len(w) == len(WindowStore(cfg.out_dir, "sim").windows)
    assert (w.loc[w["label"] == "planted_jaw", "kind"] == "artifact").all()
    meta = json.loads((session_dir(planted.out_dir, "sim", "001", "1") / "meta.json").read_text())
    assert meta["run_notes"]["02"]["planted"] == {name: 4 for name in plant.PLANTED}
    saved = json.loads((tmp_path / "planted" / "sim" / "config.json").read_text())
    assert saved["plant"]["enabled"] is True

    # with eye removal, the replayed eye movements are subtracted again exactly
    clean = copy.deepcopy(planted)
    clean.eog_regression, clean.out_dir = True, str(tmp_path / "clean")
    assert prep("sim", clean, subjects=[1]) == 0
    assert main(["prep", "--dataset", "sim", "--plant", "--out-dir", cfg.out_dir, "--subjects", "1"]) == 1


def test_planted_summary_scores_the_veto():
    from eegstates.discovery import window_fates

    # Subject 1: three states. 0 is the planted rhythm (kept, candidate), 1 the planted
    # jaw noise (vetoed), 2 a kept state that swallowed some jaw windows by mistake.
    clusters = pd.DataFrame([
        dict(subject="001", cluster=0, top_tag="planted_beta_Cz", purity=0.9, veto="", candidate=True),
        dict(subject="001", cluster=1, top_tag="planted_jaw", purity=0.8, veto="artifact+spectrum", candidate=False),
        dict(subject="001", cluster=2, top_tag="left_hand", purity=0.6, veto="", candidate=False),
    ])
    tags = np.array(["planted_beta_Cz"] * 10 + ["planted_jaw"] * 10 + ["left_hand"] * 10 + ["planted_eye"] * 4)
    assign = np.array([0] * 8 + [-1] * 2 + [1] * 6 + [2] * 2 + [-1] * 2 + [2] * 10 + [-1] * 4)
    kinds = np.where(np.isin(tags, plant.ARTIFACTS), "artifact", "imagery")
    fates = pd.DataFrame(window_fates("001", tags, kinds, assign, clusters))
    beta = fates.set_index("label").loc["planted_beta_Cz"]
    assert (beta.n, beta.kept, beta.candidate, beta.vetoed, beta.no_state) == (10, 8, 8, 0, 2)

    table = plant.planted_summary(fates, clusters, n_subjects=2).set_index("planted")
    assert list(table.index) == plant.PLANTED + ["(nothing planted)"]
    assert table.loc["(nothing planted)", ["windows", "kept", "subjects"]].tolist() == [10, 1.0, "1/2"]
    assert table.loc["planted_beta_Cz", ["subjects", "windows", "found", "kept", "right"]].tolist() == ["1/2", 10, 0.8, 0.8, 1.0]
    jaw = table.loc["planted_jaw"]
    assert (jaw.found, jaw.vetoed, jaw.kept, jaw.right, jaw.checks) == (0.8, 0.6, 0.2, 0.75, "artifact spectrum")
    assert table.loc["planted_eye", "found"] == 0.0 and np.isnan(table.loc["planted_eye", "right"])
    assert table.loc["planted_theta_Fz", "windows"] == 0

    verdict = plant.planted_verdict(fates)
    assert verdict["artifact"] == dict(kept=2, vetoed=6, placed=8, windows=14)
    assert verdict["brain"] == dict(kept=8, vetoed=0, placed=8, windows=10)
    assert verdict["unplanted"] == dict(kept=10, windows=10)

    # after full eye removal the replayed eye movements are gone: not an artifact any more
    cleaned = plant.planted_summary(fates, clusters, n_subjects=2, eye_removed=True).set_index("planted")
    assert cleaned.loc["planted_eye", ["truth", "want"]].tolist() == ["removed by cleaning", ""]
    assert plant.planted_verdict(fates, eye_removed=True)["artifact"] == dict(kept=2, vetoed=6, placed=8, windows=10)
