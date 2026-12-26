import pytest

from eegstates.config import load_config


@pytest.fixture
def cfg(tmp_path):
    """Defaults, shrunk so the simulated dataset builds in a few seconds."""
    c = load_config()
    c.out_dir = str(tmp_path / "processed")
    c.sim.n_subjects = 2
    c.sim.n_runs = 1
    c.sim.trials_per_class = 2
    c.sim.rest_block_s = 20.0
    c.sim.eye_block_s = 20.0
    c.sim.snr_db = [0.0]
    c.datasets["sim"].test_subjects = [2]
    return c
