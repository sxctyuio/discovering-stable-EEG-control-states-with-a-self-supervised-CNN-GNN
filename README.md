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
pip install -e ".[dev]"
pytest
```

The tests take about 10 s and build a tiny simulated dataset. (Commands here
carry no trailing `# comments`: zsh passes those to the program when pasted.)

## Run

```bash
python -m eegstates prep --dataset sim
python -m eegstates prep --dataset bnci2a
python -m eegstates prep --dataset eegmmi
python -m eegstates summary --dataset bnci2a
```

| Dataset | Download | Written | Time |
| --- | --- | --- | --- |
| `sim` | none | 0.7 GB | about 1 min |
| `bnci2a` | 18 files, 0.75 GB, kept in `data/raw/bnci2a` | about 1.8 GB | under 1 min once downloaded |
| `eegmmi` | about 3.4 GB, kept in `~/mne_data` | about 7 GB | several minutes plus the download |

BCI IV 2a files are fetched from bnci-horizon-2020.eu, falling back to the Graz
server, and reused once they are in `data/raw/bnci2a`. To fetch them by hand:

```bash
mkdir -p data/raw/bnci2a
for s in 1 2 3 4 5 6 7 8 9; do for k in T E; do curl -fL -o data/raw/bnci2a/A0${s}${k}.mat https://bnci-horizon-2020.eu/database/data-sets/001-2014/A0${s}${k}.mat; done; done
```

Useful options: `--subjects 1 2` to do a few subjects first, `--raw-dir DIR` to
use only the files in a folder and never download (`A01T.mat ...` for 2a,
`S001/S001R01.edf ...` for PhysioNet), `--config configs/phase1.yaml` to change
settings, `--out-dir`. A subject that fails is reported and skipped.

## What it writes

```
data/processed/<dataset>/
  windows.csv            one row per 2 s window (0.5 s step), all subjects
  splits.json            subject -> train | val | test
  config.json            the settings used
  ground_truth.json      sim only: everything that was planted
  sub-003/ses-T/
    meta.json            channel names and positions, rates, normalization, loader notes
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

## BCI IV 2a calibration runs

Each session opens with three runs without trials: eyes open, eyes closed and
eye movements. They are labelled from their signal, not their position in the
file, because the files do not follow the documented order or lengths:

- `eye_movements`: the run with the largest EOG amplitude.
- `eyes_closed`: of the other two, the one with more alpha (8-13 Hz) at POz.
- `eyes_open`: the remaining one.

On the real data the eye-movement run is always the third, and the high-alpha
run is the first in 16 of 17 sessions (the second for subject 3, session T).
Subject 4's first session has a single calibration run, the eye movements.
`prep` logs each decision with its numbers and the alpha level of the trial
runs for comparison, and saves them under `run_notes` in `meta.json`. A
decision with a thin margin is logged as a warning.

These labels say what the signal looks like, which is what the rest model
needs (the eyes are open during trials). They are not a record of what the
subject was told to do.

## What has and has not been tested

- Tested here: the whole pipeline on the simulated dataset, including that
  every planted state shows up at its own electrode and frequency after
  preprocessing; both real-dataset loaders on fake files written in the real
  formats; the calibration rule against measurements from the real 2a files.
- Tested on real data: BCI IV 2a, all 9 subjects process cleanly (95,659
  windows); subject 1 checked in detail (288 trials per session, four classes).
- Not tested: `WindowStore.as_torch()`; the built-in 2a download (the mirror
  itself works with `curl`); the PhysioNet download and its real files.
  PhysioNet subject 88 is recorded at 128 Hz and is resampled like the rest;
  add it to `datasets.eegmmi.exclude_subjects` if you would rather drop it.
