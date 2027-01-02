import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eegstates import encoder as enc                          # noqa: E402
from eegstates import pretrain as pt                          # noqa: E402
from eegstates.cli import main, prep                          # noqa: E402
from eegstates.loaders.bnci2a import EEG_NAMES                # noqa: E402


def test_masks_hide_what_they_say():
    cfg = pt.PretrainConfig()
    g = torch.Generator().manual_seed(0)
    hidden, kind = pt.make_masks(300, 22, 20, 0.1, cfg, g)
    assert hidden.shape == (300, 22, 20) and set(kind.tolist()) == {0, 1, 2}
    electrodes, span, future = (hidden[kind == k] for k in range(3))
    # a fifth of the electrodes, for the whole window
    per_electrode = electrodes.all(dim=2)
    assert (per_electrode.sum(dim=1) == 4).all() and (electrodes.any(dim=2) == per_electrode).all()
    # 0.4 s in the middle, on every electrode, never touching the start or the forecast stretch
    assert (span.all(dim=1) == span.any(dim=1)).all() and (span[:, 0].sum(dim=1) == 4).all()
    assert not span[:, :, 0].any() and not span[:, :, 15:].any()
    # the last 0.5 s, on every electrode
    assert future[:, :, 15:].all() and not future[:, :, :15].any()


def test_hidden_input_cannot_reach_the_output_except_through_neighbours():
    torch.manual_seed(0)
    a = torch.tensor(enc.distance_adjacency(EEG_NAMES))
    x = torch.randn(2, 22, 320)
    hidden = torch.zeros(2, 22, 20, dtype=torch.bool)
    hidden[:, 5] = True                                       # hide one electrode entirely
    other = x.clone()
    other[:, 5] = torch.randn(2, 320)                         # and change what was under the mask
    for variant in ("full", "cnn_only", "gnn_only"):
        model = pt.Pretrainer(enc.Encoder(variant=variant), target="both").eval()
        with torch.no_grad():
            p1, p2 = model(x, a, hidden), model(other, a, hidden)
        assert set(p1) == {"signal", "power"}
        assert p1["signal"][2].sum() == 2 * 320 and p1["power"][2].sum() == 2 * 20 * 4
        for name in p1:                                       # the answer never leaks in
            assert torch.allclose(p1[name][0], p2[name][0], atol=1e-5)
        # ... while the truth it is scored against does follow what was under the mask
        assert not torch.allclose(p1["power"][1][:, 5], p2["power"][1][:, 5])
    with pytest.raises(ValueError):
        pt.Pretrainer(enc.Encoder(), target="phase")


def test_power_target_is_per_band_standardised():
    torch.manual_seed(0)
    model = pt.Pretrainer(enc.Encoder()).eval()
    x = torch.randn(8, 22, 320) * torch.linspace(0.5, 3.0, 22).view(1, 22, 1)     # electrodes differ in strength
    hidden = torch.zeros(8, 22, 20, dtype=torch.bool)
    hidden[:, :, 15:] = True
    with torch.no_grad():
        rebuilt, truth, gone = model(x, torch.tensor(enc.distance_adjacency(EEG_NAMES)), hidden)["power"]
    assert rebuilt.shape == truth.shape == gone.shape == (8, 22, 20, 4)
    assert torch.allclose(truth.mean(dim=(0, 1, 2)), torch.zeros(4), atol=1e-4)
    assert torch.allclose(truth.std(dim=(0, 1, 2)), torch.ones(4), atol=1e-3)
    # a stronger electrode has more power in every band
    assert (truth[:, 21].mean(dim=(0, 1)) > truth[:, 0].mean(dim=(0, 1))).all()


def test_matched_variants_have_the_full_models_size():
    target = enc.count_parameters(enc.Encoder())
    for variant in ("cnn_only", "gnn_only"):
        n = enc.count_parameters(enc.matched(variant, target))
        assert abs(n - target) < 0.05 * target


def test_pretraining_learns_and_the_probe_runs(cfg, tmp_path, capsys):
    cfg.sim.trials_per_class = 6
    assert prep("sim", cfg) == 0
    args = ["pretrain", "--data", "sim", "--out-dir", cfg.out_dir, "--epochs", "2", "--steps", "25",
            "--batch-size", "32", "--device", "cpu", "--models-dir", str(tmp_path / "models")]
    assert main(args) == 0
    assert main(args + ["--variant", "cnn_only"]) == 0
    out = capsys.readouterr().out
    assert main(args + ["--target", "signal"]) == 0
    out = capsys.readouterr().out
    assert "86209 parameters" in out and "explained on held-out subjects" in out

    log = json.loads((tmp_path / "models" / "full_power_seed0.json").read_text())
    assert log["encoder"]["variant"] == "full" and log["config"]["target"] == "power" and len(log["history"]) == 2
    assert log["history"][-1]["train_loss"] < log["history"][0]["train_loss"]
    # with the graph, a hidden electrode can be rebuilt from its neighbours; without it, it cannot
    cnn = json.loads((tmp_path / "models" / "cnn_only_power_seed0.json").read_text())
    signal = json.loads((tmp_path / "models" / "full_signal_seed0.json").read_text())
    assert log["history"][-1]["sim_electrodes"] > 0.03 and abs(cnn["history"][-1]["sim_electrodes"]) < 0.02
    assert signal["history"][-1]["sim_electrodes"] > 0.15

    model = pt.load_encoder(tmp_path / "models" / "full_power_seed0.pt")
    fresh = pt.load_encoder(tmp_path / "models" / "full_power_seed0.pt", trained=False)
    a = torch.tensor(enc.distance_adjacency(EEG_NAMES))
    x = np.random.default_rng(0).standard_normal((5, 22, 320)).astype(np.float32)
    f = pt.node_features(model, x, a)
    assert f.shape == (5, 22 * 64) and not np.allclose(f, pt.node_features(fresh, x, a))

    models = [str(tmp_path / "models" / f"{name}_seed0.pt") for name in ("full_power", "cnn_only_power", "full_signal")]
    table = pt.probe(cfg.out_dir, "sim", models, role="all", device="cpu", results_dir=str(tmp_path / "probe"))
    # one untrained reference per design, not per checkpoint
    assert set(table.model) == {"full_power_seed0", "cnn_only_power_seed0", "full_signal_seed0", "untrained full",
                                "untrained cnn_only", "covariance features"}
    assert table.window_acc.between(0, 1).all() and (table.chance < 0.3).all()
    assert table[table.model == "covariance features"].trial_acc.mean() > 0.4       # the planted classes are there to find
    assert main(["probe", "--dataset", "sim", "--out-dir", cfg.out_dir, "--role", "all", "--device", "cpu",
                 "--models", *models, "--results-dir", str(tmp_path / "probe")]) == 0
    assert "mean over subjects" in capsys.readouterr().out
