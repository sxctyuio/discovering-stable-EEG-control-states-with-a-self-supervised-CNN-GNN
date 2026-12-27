import numpy as np
import pandas as pd
import pytest

from eegstates import baselines
from eegstates.cli import main, prep
from eegstates.features import band_power, covariances, tangent_space, window_features
from eegstates.store import WindowStore


def test_band_power_finds_a_planted_rhythm():
    rng = np.random.default_rng(0)
    sfreq, t = 160.0, np.arange(320) / 160.0
    x = rng.standard_normal((5, 4, 320))
    x[:, 2] += 5 * np.sin(2 * np.pi * 10 * t)            # alpha on channel 2
    f = band_power(x, sfreq).reshape(5, 4, 4)            # windows x bands x channels
    assert f.shape == (5, 4, 4)
    alpha = f[:, 1]
    assert (alpha.argmax(axis=1) == 2).all()
    assert (alpha[:, 2] - f[:, 0, 2] > 2).all()          # far above the same channel's theta


def test_tangent_space():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((30, 6, 320))
    x -= x.mean(axis=1, keepdims=True)                   # average reference: singular covariance
    cov = covariances(x)
    ts, ref = tangent_space(cov)
    assert ts.shape == (30, 21) and np.isfinite(ts).all()
    # the reference maps to the origin, and scaling a matrix moves it along the diagonal
    assert np.allclose(tangent_space(ref[None], ref)[0], 0, atol=1e-10)
    doubled = tangent_space(2 * ref[None], ref)[0][0]
    rows, cols = np.triu_indices(6)
    assert np.allclose(doubled[rows == cols], np.log(2)) and np.allclose(doubled[rows != cols], 0)
    with pytest.raises(ValueError):
        window_features(x, 160.0, "wavelets")


def test_best_map_undoes_a_relabelling():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 4, 200)
    clusters = np.array([2, 0, 3, 1])[y]
    assert baselines.mapped_accuracy(clusters, y, 4) == 1.0
    # with shuffled labels the best map still beats 1/k, which is why chance is measured
    assert 0.25 < baselines.chance_accuracy(clusters, y, 4, rng) < 0.40


@pytest.fixture
def sim_store(cfg):
    cfg.sim.trials_per_class = 8
    assert prep("sim", cfg) == 0
    return cfg, WindowStore(cfg.out_dir, "sim")


def test_kmeans_baseline_on_planted_states(sim_store, tmp_path):
    cfg, store = sim_store
    assert baselines.subjects_with_role(store, "train") == ["001"]
    assert baselines.subjects_with_role(store, "test") == ["002"]
    assert baselines.sessions_of(store, "001") == ("1", ["2"])

    row = baselines.kmeans_subject(store, "001", features="riemann")
    assert row["k"] == 6 and row["n_fit"] > 80 and row["n_test"] > 80
    assert row["fit_ari"] > 0.3 and row["test_ari"] > 0.3          # 0 dB: clearly recoverable
    assert row["fit_acc"] > row["chance_acc"] + 0.2
    assert row["test_acc"] > 0.5                                    # session 1's map holds in session 2

    table = baselines.run_baseline(cfg.out_dir, "sim", "kmeans", role="train",
                                   results_dir=str(tmp_path / "res"), features="bandpower")
    assert table["subject"].tolist() == ["001", "mean"]
    saved = pd.read_csv(tmp_path / "res" / "sim_kmeans_bandpower_train.csv", dtype={"subject": str})
    assert saved["subject"].tolist() == ["001", "mean"]


def test_eegnet_baseline_runs(sim_store, tmp_path, capsys):
    pytest.importorskip("torch")
    cfg, store = sim_store
    row = baselines.eegnet_subject(store, "001", epochs=3, device="cpu")
    assert row["n_train"] + row["n_val"] == len(store.select(
        baselines.TASK_QUERY.format(subject="001", session="1")))
    assert 0 <= row["test_acc"] <= 1 and 0 <= row["test_trial_acc"] <= 1 and 1 <= row["best_epoch"] <= 3

    code = main(["baseline", "--dataset", "sim", "--method", "eegnet", "--subjects", "1", "--epochs", "2",
                 "--device", "cpu", "--out-dir", cfg.out_dir, "--results-dir", str(tmp_path / "res")])
    assert code == 0 and "test_trial_acc" in capsys.readouterr().out
    assert (tmp_path / "res" / "sim_eegnet_subset.csv").exists()


def test_validation_split_keeps_trials_whole():
    y = np.repeat([0, 1], 20)
    trials = np.repeat(np.arange(20), 2)                 # two overlapping windows per trial
    val = baselines._split_trials(y, trials, 0.2, np.random.default_rng(0))
    assert not set(trials[val]) & set(trials[~val])
    assert val.sum() == 8 and set(y[val]) == {0, 1}
