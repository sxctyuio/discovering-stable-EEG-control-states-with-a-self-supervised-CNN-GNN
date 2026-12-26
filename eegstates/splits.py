"""Which data each stage may see.

Splits are by subject, never by window, so no person is on both sides.

    train     pretrain the encoder and tune thresholds (all sessions)
    val       held-out subjects for checking pretraining
    discover  first session of a test subject: fit the rest model, cluster
    holdout   later sessions of a test subject: scored once, never fitted on

For BCI IV 2a that puts session E of the test subjects in `holdout`, which is
the replication test.
"""

from __future__ import annotations

import zlib

import numpy as np

from .config import Config

FIRST_SESSION = {"bnci2a": "T", "eegmmi": "1", "sim": "1"}


def subject_roles(dataset: str, universe: list[int], cfg: Config) -> dict[str, str]:
    """subject id ("003") -> "train" | "val" | "test"."""
    ds = cfg.datasets[dataset]
    universe = sorted(set(universe) - set(ds.exclude_subjects))
    rng = np.random.default_rng([cfg.seed, zlib.crc32(dataset.encode())])
    if ds.test_subjects is not None:
        test = sorted(set(ds.test_subjects) & set(universe))
    else:
        k = min(ds.n_test_subjects, len(universe))
        test = sorted(rng.choice(universe, size=k, replace=False).tolist()) if k else []
    rest = [s for s in universe if s not in test]
    n_val = int(round(ds.val_fraction * len(rest)))
    val = sorted(rng.choice(rest, size=n_val, replace=False).tolist()) if n_val else []
    roles = {}
    for s in universe:
        roles[f"{s:03d}"] = "test" if s in test else "val" if s in val else "train"
    return roles


def split_of(dataset: str, role: str, session: str) -> str:
    if role != "test":
        return role
    return "discover" if session == FIRST_SESSION.get(dataset, session) else "holdout"
