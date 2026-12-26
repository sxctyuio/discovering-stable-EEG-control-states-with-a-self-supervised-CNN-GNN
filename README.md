# eegstates: Phase 1 data pipeline

Preprocessing for the "discovering stable EEG control states" project. It turns
three sources into one on-disk format:

| Dataset | Flag | What it is |
| --- | --- | --- |
| BCI Competition IV 2a | `bnci2a` | 9 subjects, 22 EEG + 3 EOG, 250 Hz, two sessions. Main testbed. |
| PhysioNet EEG Motor Movement/Imagery | `eegmmi` | 109 subjects, 64 EEG, 160 Hz. Pretraining volume. |
| Simulated | `sim` | Planted cortical states and planted artifacts with ground truth. |

## Install

```bash
pip install -e ".[dev]"          # mne, numpy, scipy, pandas, pyyaml, pytest
pip install moabb                # only needed to download BCI IV 2a
pytest                           # ~10 s, builds a tiny simulated dataset
```

## Run

```bash
python -m eegstates prep --dataset sim                    # ~1 min, 0.7 GB
python -m eegstates prep --dataset bnci2a                 # downloads 18 .mat files, writes ~1.7 GB
python -m eegstates prep --dataset eegmmi                 # downloads ~3.4 GB, writes ~7 GB
python -m eegstates summary --dataset bnci2a
```

Useful options: `--subjects 1 2` to do a few subjects first, `--raw-dir DIR` to
use files you already downloaded (`A01T.mat ...` for 2a, `S001/S001R01.edf ...`
for PhysioNet), `--config configs/phase1.yaml` to change settings, `--out-dir`.
A subject that fails (for example a broken download) is reported and skipped.

## What it writes

```
data/processed/<dataset>/
  windows.csv            one row per 2 s window (0.5 s step), all subjects
  splits.json            subject -> train | val | test
  config.json            the settings used
  ground_truth.json      sim only: everything that was planted
  sub-003/ses-T/
    meta.json            channel names and positions, rates, normalization
    run-04_enc.npy       encoder copy   (EEG channels x samples, float32)
    run-04_wide.npy      wide-band copy (EEG then EOG channels x samples, float32)
    run-04_segments.csv  what happened when
    windows.csv
```

- **Encoder copy:** 4-40 Hz, common average reference, resampled to 160 Hz,
  robust z-score per channel per session.
- **Wide-band copy:** native rate, mains notch, 0.5 Hz high-pass, common average
  reference, microvolts, EOG channels kept. For the artifact veto. Not written
  for `eegmmi` by default (`datasets.eegmmi.save_wide`).
- Runs are stored continuous and windows are cut on read, so nothing is stored
  four times over.

`windows.csv` columns:

| Column | Meaning |
| --- | --- |
| `kind` | `rest`, `fixation`, `imagery`, `movement`, `break`, `artifact`, `none` |
| `label` | the class (`left_hand`, `eyes_open`, `jaw_clench`, ...). For scoring only. |
| `pure` | the window lies inside one segment |
| `task_free` | the window touches no imagery, movement or artifact segment |
| `post_cue` | the window touches the first second after a cue |
| `t_from_cue` | window start minus cue time |
| `trial`, `flag` | trial number in the session; 1 if the dataset marked the trial as contaminated |
| `split` | `train`, `val`, `discover`, `holdout` |

Splits are by subject. For the held-out subjects, the first session is
`discover` and the second is `holdout`, which must never be fitted on.

## Read windows

```python
from eegstates.store import WindowStore

store = WindowStore("data/processed", "bnci2a")
task = store.select("split == 'discover' and pure and not post_cue and kind == 'imagery'")
rest = store.select("split == 'discover' and task_free and label != 'eyes_closed'")
x, row = task[0]                       # x: (22, 320) float32
veto = task.select(copy="wide")        # same windows, wide-band: (25, 500)
loader_ds = store.select("split == 'train'").as_torch()
```

## Simulated data

`eegstates/loaders/sim.py` is the Python stand-in for SEREEGA, which needs
MATLAB and EEGLAB. Same recipe: sources in a head model (MNE's four-layer
sphere), projected to the 2a electrodes through a lead field.

- Cortical states, cued for 4 s: `mu_erd_C3`, `mu_erd_C4`, `beta_on_Cz`,
  `theta_on_Fz`.
- Cued artifacts, just as sustained and repeatable: `jaw_clench`,
  `eye_movements`. Discovery should find them; the veto should reject them.
- Always on: 1/f background, parietal alpha, sensor noise, blinks.
- Three signal-to-noise levels (-12, -6, 0 dB), two subjects each. Session 2
  has new noise, a different background level and per-electrode gain changes.

## What has and has not been tested

- Tested: the whole pipeline on the simulated dataset, including that every
  planted state shows up at its own electrode and frequency after
  preprocessing; both real-dataset loaders on full-size fake files written in
  the real formats (2a `.mat`, PhysioNet EDF with the dotted channel names).
- Not tested: `WindowStore.as_torch()` (no torch where this was written), and
  the real downloads. Two things to look at on the first real run:
  1. `summary --dataset bnci2a` should show `rest / eyes_open`,
     `rest / eyes_closed` and `artifact / eye_movements` windows. They come from
     the three trial-free runs that open each session, labelled by their order
     in the file. A session with a different number of such runs is labelled
     `eog_unknown` and logged (A04T is expected to have one: eye movements).
  2. PhysioNet subject 88 is recorded at 128 Hz. It is resampled like the rest;
     add it to `datasets.eegmmi.exclude_subjects` if you would rather drop it.
