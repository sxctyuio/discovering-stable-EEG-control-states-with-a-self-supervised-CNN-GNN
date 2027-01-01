import numpy as np
import pandas as pd
import pytest

from eegstates import discovery
from eegstates.artifacts import artifact_features, outer_ring
from eegstates.cli import main, prep
from eegstates.loaders.bnci2a import EEG_NAMES, EOG_NAMES
from eegstates.loaders.sim import ARTIFACT_CLASSES, STATES
from eegstates.store import WindowStore


def _positions():
    import mne
    from eegstates.montage import montage_1005
    info = mne.create_info(EEG_NAMES, 250.0, "eeg")
    info.set_montage(montage_1005(), verbose="ERROR")
    return {ch["ch_name"]: ch["loc"][:3].tolist() for ch in info["chs"]}


def test_artifact_features_respond_to_what_they_name():
    rng = np.random.default_rng(0)
    pos, fs, t = _positions(), 250.0, np.arange(500) / 250.0
    x = rng.standard_normal((4, 25, 500)) * 5
    x[1, 22:] += 200 * np.sign(np.sin(2 * np.pi * 0.8 * t)) * np.array([[-1], [0], [1]])   # saccades
    x[2, :22] += 40 * rng.standard_normal((22, 500))                                        # broadband muscle
    x[3, EEG_NAMES.index("C3")] += 30 * np.sin(2 * np.pi * 11 * t)                          # a brain rhythm
    f, names, high = artifact_features(x, fs, EEG_NAMES, EOG_NAMES, pos)
    assert f.shape == (4, len(names)) and high.shape == (4, 22) and np.isfinite(f).all()
    col = names.index

    assert f[1, col("eog_rms_EOG1-EOG3")] - f[0, col("eog_rms_EOG1-EOG3")] > 2
    assert f[2, col("muscle_ring_mean")] - f[0, col("muscle_ring_mean")] > 2
    # an 11 Hz rhythm is not an artifact: no feature may move much because of it
    assert np.abs(f[3] - f[0]).max() < 1.0

    ring = [EEG_NAMES[i] for i in outer_ring(pos, EEG_NAMES)]
    assert "Cz" not in ring and {"C5", "C6", "POz"} <= set(ring)

    # without EOG channels, slow frontal power stands in when the cap has frontal-pole sites
    names64 = ["Fp1", "Fp2", "Cz", "Pz"]
    pos64 = {n: p for n, p in zip(names64, [[-.03, .1, 0], [.03, .1, 0], [0, 0, .1], [0, -.07, .08]])}
    f2, n2, _ = artifact_features(rng.standard_normal((3, 4, 320)), 160.0, names64, [], pos64)
    assert n2[0] == "frontal_slow_power" and f2.shape == (3, len(n2))


def _session(runs, starts, post_cue):
    w = pd.DataFrame(dict(run=runs, start_s=starts, post_cue=post_cue, task_free=True, label="",
                          kind="rest", trial=-1, pure=True))
    n = len(w)
    return discovery.Session("1", w, np.zeros((n, 3)), np.zeros((n, 4)), None, None, ["a"], 0.5, 2.0)


def test_episodes_are_unbroken_stretches():
    s = _session(["00"] * 6 + ["01"] * 3, [0, .5, 1, 1.5, 3.0, 3.5, 0, .5, 1], [False] * 9)
    assign = np.array([0, 0, 0, -1, 0, 0, 0, 1, 1])
    e = discovery.episodes(s, assign)
    # 3 in a row, a rest window, 2 after a gap in time, then a new run starts a new stretch
    assert e[["cluster", "run", "n"]].values.tolist() == [
        [0, "00", 3], [-1, "00", 1], [0, "00", 2], [0, "01", 1], [1, "01", 2]]
    assert e["span_s"].tolist() == [3.0, 2.0, 2.5, 2.0, 2.5]


def test_cv_auc():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 200)
    groups = np.tile(np.repeat(["a", "b", "c", "d"], 50), 2)
    separable = rng.standard_normal((400, 3)) + 3 * y[:, None]
    assert discovery.cv_auc(separable, y, groups, 0) > 0.95
    assert 0.35 < discovery.cv_auc(rng.standard_normal((400, 3)), y, groups, 0) < 0.65
    assert np.isnan(discovery.cv_auc(separable[:210], y[:210], groups[:210], 0))    # 10 positives
    # a class confined to one group still gets a score (falls back to stratified folds)
    one_run = np.where(y == 1, "z", groups)
    assert discovery.cv_auc(separable, y, one_run, 0) > 0.95


def test_blocks_split_runs_in_time_and_do_not_overlap():
    starts = np.arange(0, 70, 0.5)
    s = _session(["00"] * len(starts) + ["01"] * 4, list(starts) + [0, .5, 1, 1.5], [False] * (len(starts) + 4))
    ids, clear = s.blocks(30.0)
    assert list(pd.unique(ids)) == ["00_0", "00_1", "00_2", "01_0"]
    # the first three windows of each block (starts 0, 0.5, 1.0) reach back into the block before
    assert not clear[:3].any() and clear[3] and not clear[60:63].any() and clear[63]
    kept = starts[clear[:len(starts)]]
    last_of_block_0, first_of_block_1 = kept[kept < 30].max(), kept[kept >= 30].min()
    assert last_of_block_0 + s.length_s <= first_of_block_1          # no shared samples


def test_rest_ratio():
    s = _session(["00"] * 8, np.arange(8) * 0.5, [False] * 8)
    s.windows["task_free"] = [True, True, True, True, False, False, False, False]
    raw = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    # half the windows are rest; cluster 0 is all rest, cluster 1 a third, cluster 2 none
    assert np.allclose(discovery.rest_ratios(s, raw, 3), [2.0, 2 / 3, 0.0])


def test_recentring_per_run_removes_a_drift_between_runs():
    rng = np.random.default_rng(0)
    n, ch = 300, 4
    x = rng.standard_normal((2 * n, ch, 200))
    x[n:] *= np.array([1.0, 1.6, 0.7, 1.2])[None, :, None]        # the second run: every channel's gain has moved
    cov = np.einsum("nct,ndt->ncd", x, x) / 200
    runs = np.array(["01"] * n + ["02"] * n)
    rest = np.tile(np.arange(n) % 2 == 0, 2)

    def gap(tangent):                                             # how far apart the two runs sit
        return np.linalg.norm(tangent[:n].mean(axis=0) - tangent[n:].mean(axis=0))

    whole = discovery.recentred_tangent(cov, rest, runs, "session")
    per_run = discovery.recentred_tangent(cov, rest, runs, "run")
    assert whole.shape == per_run.shape == (2 * n, ch * (ch + 1) // 2)
    assert gap(whole) > 0.5 and gap(per_run) < 0.1 * gap(whole)
    # a run with too little rest of its own falls back to the session's reference
    few = rest & ~((runs == "02") & (np.arange(2 * n) > n + 20))
    assert np.allclose(discovery.recentred_tangent(cov, few, runs, "run")[n:],
                       discovery.recentred_tangent(cov, few, runs, "session")[n:])
    with pytest.raises(ValueError):
        discovery.recentred_tangent(cov, rest, runs, "trial")


def test_rest_can_be_the_rest_block_alone():
    n = 400
    s = _session(["00"] * 150 + ["01"] * 250, np.arange(n) * 0.5, [False] * n)
    s.windows["task_free"] = np.r_[np.ones(150, bool), np.arange(250) % 2 == 0]
    s.windows["trial"] = np.r_[np.full(150, -1), np.arange(250) // 10]
    s.windows["label"] = np.r_[["eyes_closed"] * 30, ["eyes_open"] * 120, [""] * 250]
    assert s.idle.sum() == 120 + 125 and s.rest_block.sum() == 120
    assert np.array_equal(s.rest, s.idle)                       # the default: every idle window
    s.rest_source = "block"
    assert np.array_equal(s.rest, s.rest_block) and not s.rest[150:].any()
    s.windows.loc[:99, "label"] = "eyes_closed"                 # a block too short to judge by: back to every idle window
    assert s.rest_block.sum() == 50 and np.array_equal(s.rest, s.idle)


def test_artifact_level_is_one_sided():
    rng = np.random.default_rng(0)
    f = rng.standard_normal((600, 3))
    member = np.arange(600) < 200
    names = ["muscle_all", "slow_power_max", "eog_mean_EOG1-EOG3"]
    level, name = discovery.artifact_level(f, names, member, ~member)
    assert 0.4 < level < 0.6                                   # nothing differs

    more = f.copy()
    more[member, 0] += 3.0                                     # the state has more muscle activity
    assert discovery.artifact_level(more, names, member, ~member) == (pytest.approx(0.98, abs=0.02), "muscle_all")
    less = f.copy()
    less[~member, 0] += 3.0                                    # the state has *less*: not an artifact
    assert discovery.artifact_level(less, names, member, ~member)[0] < 0.6
    gaze = f.copy()
    gaze[member, 2] -= 4.0                                     # looking the other way counts, whichever way
    assert discovery.artifact_level(gaze, names, member, ~member) == (pytest.approx(0.98, abs=0.02), names[2])
    assert np.isnan(discovery.artifact_level(f, names, np.arange(600) < 10, ~member)[0])


def test_a_state_is_compared_within_its_own_condition():
    n = 400
    s = _session(["00"] * n, np.arange(n) * 0.5, [False] * n)
    s.windows["trial"] = np.where(np.arange(n) < 200, 0, -1)
    s.windows["kind"] = np.where(np.arange(n) < 200, "imagery", "break")
    s.windows["task_free"] = np.arange(n) >= 200
    cfg = discovery.DiscoveryConfig()

    task_state = np.arange(n) < 60                             # lives in the task, with a few strays
    task_state[[210, 211]] = True
    inside, reference, name = discovery.comparison_windows(s, task_state, cfg)
    assert name == "task" and inside.sum() == 60 and reference.sum() == 140 and not reference[200:].any()

    break_state = (np.arange(n) >= 300)
    inside, reference, name = discovery.comparison_windows(s, break_state, cfg)
    assert name == "off-task" and inside.sum() == 100 and reference.sum() == 100 and not reference[:200].any()

    whole_task = np.arange(n) < 190                            # nearly every task window: nothing left to compare with
    inside, reference, name = discovery.comparison_windows(s, whole_task, cfg)
    assert name == "rest" and inside.sum() == 190 and reference.sum() == 200


def test_eye_check_on_cleaned_data_follows_the_subtracted_eye_activity():
    rng = np.random.default_rng(0)
    n, n_ch = 400, 3
    width = 4 * n_ch                                           # four bands
    s = _session(["00"] * n, np.arange(n) * 0.5, [False] * n)
    s.eeg_names = ["Fz", "Cz", "Pz"]
    member = np.arange(n) < 100
    s.windows["task_free"] = ~member
    assign = np.where(member, 0, discovery.REST)
    z = rng.standard_normal((n, 3)) + 3.0 * member[:, None]
    eye_shape = np.zeros(width)
    eye_shape[0] = 1.0                                         # theta at Fz
    brain_shape = np.zeros(width)
    brain_shape[2 * n_ch + 1] = 1.0                            # beta at Cz

    def eye_sim(pattern, leak_member, leak_rest):
        s.bandpower = 0.01 * rng.standard_normal((n, width)) + np.outer(member, pattern)
        s.leak_power = np.full((n, width), -12.0)
        s.leak_power[member] += eye_shape * leak_member
        s.leak_power[~member] += eye_shape * leak_rest
        return discovery.veto_checks(s, assign, z, 0, discovery.DiscoveryConfig())

    # the state looks like eye activity and had much more of it than rest: leftover leakage
    out = eye_sim(0.8 * eye_shape, 13.0, 0.0)
    assert out["eye_sim"] > 0.9 and "eye" in out["veto"]
    # on cleaned data the check has its own threshold, lower than the plain-data one
    mixed = eye_sim(0.8 * (0.5 * eye_shape + brain_shape), 13.0, 0.0)
    assert 0.35 < mixed["eye_sim"] < 0.7 and "eye" in mixed["veto"]
    assert "eye" not in discovery.veto_checks(s, assign, z, 0, discovery.DiscoveryConfig(eye_explained=0.7))["veto"]
    # same eye activity, but the state is a beta change at Cz
    out = eye_sim(0.8 * brain_shape, 13.0, 0.0)
    assert out["eye_sim"] < 0.2 and "eye" not in out["veto"] and out["peak"] == "beta@Cz"
    # the state looks like eye activity, but it and rest had the same amount
    assert eye_sim(0.8 * eye_shape, 13.0, 13.0)["eye_sim"] < 0.2
    # ... or far too little to make a change of that size
    assert eye_sim(0.8 * eye_shape, 9.0, 0.0)["eye_sim"] < 0.5
    # rest had more eye activity and the state has *more* theta at Fz: not explained by it
    assert eye_sim(0.8 * eye_shape, 0.0, 13.0)["eye_sim"] < 0.01
    # rest had more eye activity and the state has less theta at Fz: explained
    assert eye_sim(-0.8 * eye_shape, 0.0, 13.0)["eye_sim"] > 0.9


@pytest.fixture
def sim_data(cfg):
    cfg.sim.n_runs = 2
    cfg.sim.trials_per_class = 8
    assert prep("sim", cfg) == 0
    return cfg


def test_discovery_keeps_planted_states_and_vetoes_planted_artifacts(sim_data, tmp_path, capsys):
    cfg = sim_data
    store = WindowStore(cfg.out_dir, "sim")
    clusters, summary = discovery.discover_subject(store, "001", discovery.DiscoveryConfig())
    assert (clusters.rest_ratio <= 0.5).all() and summary["auc_task_rest"] > 0.75
    assert summary["state_share_task"] > 5 * summary["state_share_rest"]

    jaw = clusters[clusters.top_tag == "jaw_clench"]
    assert len(jaw) == 1 and jaw.purity.iloc[0] > 0.7
    # the jaw clench is everything a control state should be, except that it is muscle
    assert jaw.sustained.iloc[0] and jaw.replicated.iloc[0] and not jaw.candidate.iloc[0]
    assert "artifact" in jaw.veto.iloc[0] and "spectrum" in jaw.veto.iloc[0]
    assert jaw.peak.iloc[0].startswith("gamma@")
    assert jaw.art_feature.iloc[0].startswith("muscle_") and jaw.art_ref.iloc[0] == "task"
    assert jaw.misses.iloc[0] == "" and summary["eye_run_peak"].startswith("theta@")

    candidates = clusters[clusters.candidate]
    assert len(candidates) >= 1
    assert set(candidates.top_tag) <= set(STATES) and (candidates.veto == "").all()
    assert not clusters[clusters.top_tag.isin(ARTIFACT_CLASSES)].candidate.any()
    # no cortical cluster is vetoed
    cortical = clusters[clusters.top_tag.isin(list(STATES))]
    assert len(cortical) >= 2 and (cortical.veto == "").all()
    assert summary["ari_s1"] > 0.3 and summary["ari_s2"] > 0.3
    assert summary["artifact_vetoed"].split("/")[0] == summary["artifact_vetoed"].split("/")[1]

    code = main(["discover", "--dataset", "sim", "--out-dir", cfg.out_dir,
                 "--results-dir", str(tmp_path / "res")])
    out = capsys.readouterr().out
    assert code == 0 and "jaw_clench" in out and "per subject" in out
    assert out.strip().splitlines()[-1].split()[0] == "all"          # the last row holds totals

    # the artifact features find the trials the simulation marks as contaminated
    rows, pooled = discovery.flagged_trials(store, "001")
    flagged = pd.DataFrame(rows)
    assert list(flagged.session) == ["1", "2"]
    assert (flagged.n_trials == 96).all() and (flagged.flagged_trials == 32).all()     # 2 of 6 classes
    assert (flagged.auc > 0.95).all() and (flagged.level > 0.7).all()
    # per trial: the worst window anywhere in the trial
    assert (flagged.auc_trial > 0.95).all() and (flagged.level_trial > 0.7).all()
    assert [p[0].shape for p in pooled] == [(96, len(discovery.load_session(store, "001", "1").artifact_names))] * 2
    assert all(p[1].sum() == 32 for p in pooled)
    code = main(["artifact-check", "--dataset", "sim", "--out-dir", cfg.out_dir,
                 "--results-dir", str(tmp_path / "check")])
    out = capsys.readouterr().out
    assert code == 0 and "mean over sessions" in out and "all 2 sessions pooled" in out
    assert (tmp_path / "check" / "sim_train.csv").exists()

    # the walk from the baseline to discovery, one step at a time
    from eegstates import parity
    steps, per_cluster = parity.ladder_subject(store, "001")
    ladder = pd.DataFrame(steps).set_index("step")
    per_cluster = pd.DataFrame(per_cluster)
    assert len(per_cluster) == 12 and per_cluster.state.sum() == summary["n_states"]
    assert (per_cluster.rest_calibration > 0).all() and (per_cluster.rest_between > 0).all()
    assert per_cluster[["rest_ratio", "ratio_between"]].notna().all().all()
    # too few calibration rest windows in this small dataset to judge by them alone
    assert (per_cluster.rest_calibration < 50).all() and per_cluster.ratio_calibration.isna().all()
    assert np.isnan(ladder.loc["7, rest = calibration", "ari_s1"])
    assert (per_cluster.rest_ratio[per_cluster.state] <= 0.5).all()
    assert ladder.loc["7, limit 1.0", "n_states"] >= ladder.loc["7 states only", "n_states"]
    assert list(ladder.index) == parity.STEPS
    assert ladder.loc["1 baseline", "ari_s1"] > 0.2
    assert ladder.drop("7, rest = calibration")[["ari_s2", "ami_s1", "ami_s2"]].notna().all().all()
    # the last two steps are discovery's own clusters and states
    assert abs(ladder.loc["7 states only", "ari_s1"] - summary["ari_s1"]) < 1e-9
    code = main(["parity", "--dataset", "sim", "--out-dir", cfg.out_dir, "--results-dir", str(tmp_path / "par")])
    assert code == 0 and "7 states only" in capsys.readouterr().out

    # is the time between trials really rest? Nothing lingers in the simulation.
    from eegstates import restcheck
    by_delay, row = restcheck.rest_check_subject(store, "001")
    assert row["task"] > 0.2 and abs(row["after"]) < 0.1 and abs(row["before"]) < 0.1
    assert abs(row["drift_task"]) < 0.1 and row["n_rest_between"] > 100
    assert by_delay["delay_s"].dropna().between(0.0, 3.0).all()
    code = main(["rest-check", "--dataset", "sim", "--out-dir", cfg.out_dir, "--results-dir", str(tmp_path / "rc")])
    assert code == 0 and "chance level" in capsys.readouterr().out
    saved = pd.read_csv(tmp_path / "res" / "sim_train_clusters.csv", dtype={"subject": str})
    assert set(saved.subject) == {"001"} and (tmp_path / "res" / "sim_train_config.json").exists()

    # the older window-by-window novelty is still available
    by_window, summary_w = discovery.discover_subject(store, "001", discovery.DiscoveryConfig(novelty="window"))
    assert len(by_window) >= 2 and "rest_ratios" not in summary_w
    assert not by_window[by_window.top_tag.isin(ARTIFACT_CLASSES)].candidate.any()
    with pytest.raises(ValueError):
        discovery.discover_subject(store, "001", discovery.DiscoveryConfig(novelty="both"))


def test_discovery_without_a_wide_copy_skips_the_artifact_checks(sim_data):
    cfg = sim_data
    cfg.datasets["sim"].save_wide = False
    cfg.out_dir = cfg.out_dir + "_nowide"
    assert prep("sim", cfg, subjects=[1]) == 0
    clusters, _ = discovery.discover_subject(WindowStore(cfg.out_dir, "sim"), "001", discovery.DiscoveryConfig())
    assert clusters.auc_art_rest.isna().all() and clusters.hf_ratio.isna().all()
    assert clusters.art_level.isna().all() and (clusters.veto.fillna("") != "artifact").all()
    assert clusters.eye_sim.notna().any() and clusters.cue_enrich.notna().all()
