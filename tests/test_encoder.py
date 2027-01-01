import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eegstates import encoder as enc                          # noqa: E402
from eegstates.loaders.bnci2a import EEG_NAMES                # noqa: E402

FOUR = ["FC3", "FC1", "C3", "C4"]       # FC3, FC1 and C3 are neighbours; C4 is far from all three


def test_distance_adjacency_ties_neighbours_only():
    a = enc.distance_adjacency(EEG_NAMES)
    assert a.shape == (22, 22) and np.allclose(a, a.T) and (np.diag(a) == 0).all()
    i = {n: k for k, n in enumerate(EEG_NAMES)}
    assert a[i["C3"], i["C1"]] > 0.3 and a[i["C3"], i["C4"]] == 0.0       # next to each other; across the head
    degree = (a > 0).sum(axis=1)
    assert degree.min() >= 2 and degree.max() <= 12
    # sigma follows the cap's own spacing, so a denser cap still ties each electrode to its own ring
    dense = enc.distance_adjacency(EEG_NAMES + ["FC5", "FC6", "CP5", "CP6", "C1h", "C2h"][:4])
    assert (dense > 0).sum(axis=1).max() <= 12
    with pytest.raises(ValueError, match="no standard position"):
        enc.distance_adjacency(["Cz", "NotAnElectrode"])
    # any case is accepted: files spell names differently
    assert np.allclose(enc.distance_adjacency(["FCZ", "cz", "Pz"]), enc.distance_adjacency(["FCz", "Cz", "Pz"]))


@pytest.mark.parametrize("variant", ["full", "cnn_only", "gnn_only"])
@pytest.mark.parametrize("edges", ["distance", "correlation"])
def test_shapes_for_any_number_of_electrodes(variant, edges):
    torch.manual_seed(0)
    model = enc.Encoder(variant=variant, edges=edges).eval()
    for names in (EEG_NAMES, EEG_NAMES[:7]):
        a = torch.tensor(enc.distance_adjacency(names))
        x = torch.randn(3, len(names), 320)
        out, nodes = model(x, a, return_nodes=True)
        assert out.shape == (3, 128) and nodes.shape == (3, len(names), 64)
        assert torch.isfinite(out).all()
    assert model.node_features(x).shape[:2] == (3, 7) and 15 <= model.node_features(x).shape[2] <= 25


def test_the_cnn_never_mixes_electrodes():
    torch.manual_seed(0)
    model = enc.Encoder().eval()
    x = torch.randn(2, 4, 320)
    changed = x.clone()
    changed[:, 2] += torch.randn(2, 320)                       # disturb one electrode
    before, after = model.node_features(x), model.node_features(changed)
    assert not torch.allclose(before[:, 2], after[:, 2])
    assert torch.allclose(before[:, [0, 1, 3]], after[:, [0, 1, 3]])


def test_the_graph_passes_a_change_to_neighbours_only():
    torch.manual_seed(0)
    a = torch.tensor(enc.distance_adjacency(FOUR))
    assert a[2, 0] > 0 and a[2, 1] > 0 and (a[3, :3] == 0).all()
    x = torch.randn(2, 4, 320)
    changed = x.clone()
    changed[:, 2] += torch.randn(2, 320)                       # disturb C3

    def moved(model):
        with torch.no_grad():
            _, n0 = model(x, a, return_nodes=True)
            _, n1 = model(changed, a, return_nodes=True)
        return (n0 - n1).abs().amax(dim=(0, 2))                # per electrode

    full = moved(enc.Encoder(variant="full").eval())
    assert full[2] > 1e-4 and full[0] > 1e-4 and full[1] > 1e-4      # C3 and its neighbours
    assert full[3] < 1e-6                                            # C4 has no path to C3
    alone = moved(enc.Encoder(variant="cnn_only").eval())
    assert alone[2] > 1e-4 and alone[[0, 1, 3]].max() < 1e-6         # without the graph nothing spreads


def test_the_order_of_electrodes_does_not_matter():
    torch.manual_seed(0)
    model = enc.Encoder().eval()
    a = torch.tensor(enc.distance_adjacency(EEG_NAMES))
    x = torch.randn(2, 22, 320)
    order = torch.randperm(22)
    with torch.no_grad():
        assert torch.allclose(model(x, a), model(x[:, order], a[order][:, order]), atol=1e-5)


def test_every_part_gets_a_gradient_and_the_variants_differ_in_size():
    torch.manual_seed(0)
    a = torch.tensor(enc.distance_adjacency(EEG_NAMES))
    sizes = {}
    for variant in ("full", "cnn_only", "gnn_only"):
        model = enc.Encoder(variant=variant)
        model(torch.randn(4, 22, 320), a).pow(2).mean().backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
        assert not missing, missing
        sizes[variant] = enc.count_parameters(model)
    assert sizes["full"] > sizes["cnn_only"] and sizes["full"] > sizes["gnn_only"]
    assert 50_000 < sizes["full"] < 500_000

    with pytest.raises(ValueError):
        enc.Encoder(variant="both")
    with pytest.raises(ValueError, match="adjacency"):
        enc.Encoder()(torch.randn(1, 22, 320))


def test_encoder_command_runs_on_prepared_data(cfg, capsys):
    from eegstates.cli import main, prep

    assert prep("sim", cfg, subjects=[1]) == 0
    assert main(["encoder", "--dataset", "sim", "--out-dir", cfg.out_dir, "--windows", "40", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "22 electrodes at 160 Hz" in out and "40 x 128" in out and "gnn_only" in out and "untrained" in out
