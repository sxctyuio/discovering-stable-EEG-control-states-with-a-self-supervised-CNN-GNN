"""Configuration: plain dataclasses, optionally overridden from a YAML file."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class WindowCfg:
    length_s: float = 2.0
    step_s: float = 0.5
    # Windows touching the first `post_cue_s` seconds after a cue are flagged,
    # so discovery can drop the visual response to the cue.
    post_cue_s: float = 1.0


@dataclass
class EncoderCopyCfg:
    """Band-limited, resampled, normalized copy that the encoder trains on."""

    l_freq: float = 4.0
    h_freq: float = 40.0
    sfreq: float = 160.0
    # "channel": robust z-score per channel per session.
    # "global":  one robust scale for the whole session (keeps topography).
    # "none":    microvolts.
    normalize: str = "channel"


@dataclass
class WideCopyCfg:
    """Wide-band copy at the native rate, in microvolts, for artifact features.

    Whether a dataset gets one is set per dataset (DatasetCfg.save_wide).
    """

    l_freq: float = 0.5
    notch: bool = True


@dataclass
class DatasetCfg:
    subjects: list[int] | None = None      # None = every subject in the dataset
    exclude_subjects: list[int] = field(default_factory=list)
    raw_dir: str | None = None             # use only the files in this folder; None = fetch
    line_freq: float = 50.0
    save_wide: bool = True                 # also write the wide-band copy
    # Subjects held out for discovery (session 1) and the final test (session 2).
    # Give an explicit list, or a count to draw with the global seed.
    test_subjects: list[int] | None = None
    n_test_subjects: int = 0
    # Fraction of the remaining subjects set aside to validate pretraining.
    val_fraction: float = 0.0


@dataclass
class SimCfg:
    n_subjects: int = 6
    n_sessions: int = 2
    n_runs: int = 3
    trials_per_class: int = 10             # per run
    sfreq: float = 250.0
    snr_db: list[float] = field(default_factory=lambda: [-12.0, -6.0, 0.0])
    n_background_dipoles: int = 60
    rest_block_s: float = 60.0
    eye_block_s: float = 30.0
    # Blink rate during a cued task relative to outside it. 1 = blinks ignore
    # the task. Below 1, the simulated subject holds blinks back during the task
    # and blinks just after it, as people told "try not to blink" do.
    blink_task_ratio: float = 1.0
    # How strongly blinks and saccades reach the EEG, as a multiple of the
    # default. At 1 eye activity is 1-3 % of the 4-40 Hz variance at Fz; BCI IV 2a
    # has 13-37 %, which takes about 4.
    eye_leak_gain: float = 1.0
    seed: int = 0


def _default_datasets() -> dict[str, DatasetCfg]:
    return {
        # Graz, Austria: 50 Hz mains. 9 subjects, sessions T and E.
        "bnci2a": DatasetCfg(line_freq=50.0, n_test_subjects=3),
        # Albany, New York: 60 Hz mains. 109 subjects, one session each.
        # Used for pretraining, which only reads the encoder copy; skipping the
        # wide-band copy halves its size on disk (about 7 GB instead of 14).
        "eegmmi": DatasetCfg(line_freq=60.0, val_fraction=0.1, save_wide=False),
        # Simulated: subject i gets snr_db[(i - 1) % 3], so 4-6 cover all levels.
        "sim": DatasetCfg(line_freq=50.0, test_subjects=[4, 5, 6]),
    }


@dataclass
class PlantCfg:
    """Known states planted into real recordings, to test the veto (see plant.py)."""
    enabled: bool = False
    share: float = 1 / 6           # of a session's cued trials, for each of the four planted states
    snr_db: float = 0.0            # planted brain rhythms, against the recording's own 4-40 Hz level
    seed: int = 0


@dataclass
class Config:
    out_dir: str = "data/processed"
    download_dir: str = "data/raw"          # where fetched raw files are kept
    seed: int = 0
    # Subtract eye activity from the EEG before anything else (see eog.py).
    # Give the result its own out_dir: it is a second copy of the dataset.
    eog_regression: bool = False
    # For testing the veto: subtract only this fraction of the fitted eye
    # activity, so a known share of it is left in the EEG.
    eog_regression_scale: float = 1.0
    window: WindowCfg = field(default_factory=WindowCfg)
    encoder_copy: EncoderCopyCfg = field(default_factory=EncoderCopyCfg)
    wide_copy: WideCopyCfg = field(default_factory=WideCopyCfg)
    datasets: dict[str, DatasetCfg] = field(default_factory=_default_datasets)
    sim: SimCfg = field(default_factory=SimCfg)
    plant: PlantCfg = field(default_factory=PlantCfg)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _update(obj: Any, values: dict[str, Any], where: str) -> None:
    names = {f.name for f in dataclasses.fields(obj)}
    for key, value in values.items():
        if key not in names:
            raise KeyError(f"unknown config key '{where}{key}'")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _update(current, value, f"{where}{key}.")
        else:
            setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> Config:
    """Defaults, with any keys present in the YAML file laid on top."""
    cfg = Config()
    if path is None:
        return cfg
    data = yaml.safe_load(Path(path).read_text()) or {}
    datasets = data.pop("datasets", {}) or {}
    _update(cfg, data, "")
    for name, values in datasets.items():
        if name not in cfg.datasets:
            cfg.datasets[name] = DatasetCfg()
        _update(cfg.datasets[name], values or {}, f"datasets.{name}.")
    if cfg.encoder_copy.normalize not in ("channel", "global", "none"):
        raise ValueError("encoder_copy.normalize must be channel, global or none")
    return cfg
