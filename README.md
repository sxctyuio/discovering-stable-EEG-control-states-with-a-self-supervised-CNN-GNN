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
pip install -e ".[dev,baselines]"
pytest
```

The tests take about 20 s and build a tiny simulated dataset. `baselines` adds
scikit-learn and PyTorch; without PyTorch the EEGNet test is skipped. (Commands here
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

## Baselines

Both work per subject, fit on the first session and score on the second, on the
windows discovery will use (cued, inside one segment, past the first second
after the cue). Class labels are only used to score.

```bash
python -m eegstates baseline --dataset bnci2a --method kmeans --features bandpower
python -m eegstates baseline --dataset bnci2a --method kmeans --features riemann
python -m eegstates baseline --dataset bnci2a --method eegnet
```

- **`kmeans`** is the unsupervised bar for Gate B: hand-made features
  (`bandpower`: log power in four bands per electrode; `riemann`: covariance
  matrices in tangent space), standardized, reduced to 20 components, clustered
  with one cluster per class.
- **`eegnet`** is the supervised pipeline check. If it is at chance, something
  upstream (labels, cue timing, filtering) is broken. It trains on 80 % of the
  first session's trials, picks the epoch with the best score on the other
  20 %, and is tested on the second session. About 150 epochs per subject.

Columns:

| Column | Meaning |
| --- | --- |
| `fit_ari`, `fit_nmi` | Agreement between clusters and hidden classes in session 1 (0 = none, 1 = perfect) |
| `fit_acc` | Accuracy under the best cluster-to-class assignment |
| `chance_acc` | The same with shuffled labels. Above 1/k, because the assignment is picked after seeing the labels |
| `test_ari`, `test_nmi` | Session 2 windows assigned to session 1's clusters |
| `test_acc` | Session 2 accuracy with session 1's cluster-to-class assignment kept fixed: does the state replicate? |
| `test_trial_acc` | EEGNet only: a trial's windows averaged before deciding |

Only the `train` subjects are scored unless you pass `--role test` (or `all`),
so the held-out subjects stay unseen until the method is frozen. `--role test`
gives the reference numbers for Gate B. Results are saved under
`results/baselines/`.

On the simulated data the `riemann` baseline tracks the planted signal-to-noise
level (adjusted Rand index about 0.7 at 0 dB, 0.3-0.5 at -6 dB, 0.1-0.2 at
-12 dB), and `bandpower` stays near 0.15 throughout.

## Discovery and the artifact veto

```bash
python -m eegstates discover --dataset bnci2a
python -m eegstates discover --dataset sim --role all
```

Per subject, fitted on the first session and applied frozen to the second:

1. Embed every window: covariance, tangent space (recentred on that session's
   own rest), standardize, PCA to 20 dimensions. This stands in for the encoder.
2. Leave out windows touching the first second after a cue.
3. Rest model: a Gaussian on the rest embeddings. A window is novel when its
   distance from rest exceeds the 95th percentile of held-back rest windows.
4. Cluster the novel windows with k-means; the number of clusters is picked by
   silhouette score unless `--k` is given.
5. Score each cluster and run the veto.

Unlike the k-means baseline, discovery is not told how many states there are
or which windows are task, so expect its agreement scores to start lower.

A cluster is a **candidate** control state when it is all of:

| Property | Test | Columns |
| --- | --- | --- |
| Sustained | Median unbroken stretch of at least 3 s (three windows in a row) | `span_s` |
| Replicated | At least 10 separate stretches, in at least half the runs; in session 2 its share is within 0.5x-2x and it is still sustained | `n_episodes`, `s2_share_ratio`, `s2_span_s` |
| Not vetoed | None of the five checks below fires | `veto` |

The veto column lists which checks fired:

| Check | Fires when | Column |
| --- | --- | --- |
| `decodable` | Eye, muscle and movement features alone tell the cluster from rest, or from the other clusters (AUC above 0.7) | `auc_art_rest`, `auc_art_others` |
| `cleaning` | The cluster stops separating from rest once everything those features explain is removed from the embedding (AUC below 0.7). Stands in for ICA cleaning | `auc_clean` |
| `diffuse` | It never separated from rest in the first place: unusual windows with nothing in common | (saved as `auc_emb`) |
| `eye` | Its band-power pattern resembles the eye-movement run's (similarity above 0.7) | `eye_sim` |
| `spectrum` | Its largest difference from rest is above 30 Hz, not within 4-30 Hz | `hf_ratio` |
| `cue` | It lives in the windows right after cues (more than twice the base rate) | `cue_enrich` |

`peak` is the band and electrode where the cluster differs most from rest.
`top_tag` and `purity` say what the cluster turned out to contain, and
`ari_s1` / `ari_s2` are the agreement with the hidden labels on the same
windows the baselines use. Those use labels and are for scoring only.

The artifact features are deliberately taken from the EOG channels and from
outside 4-30 Hz (power above 30 Hz, power below 3 Hz, kurtosis). A feature
that touches the 4-30 Hz band "decodes" a genuine rhythm change and gets it
vetoed.

Thresholds are starting values: tune them on the `train` subjects with
`--novelty-percentile`, `--k`, `--components` and `--min-run-s`, then freeze
them before running `--role test`.

On the simulated data (six subjects, default settings):

- Every jaw-clench cluster (6 of 6) is sustained and replicated, and is vetoed.
  Every eye-movement cluster is vetoed. No cortical cluster is vetoed (9 of 9).
- At the strongest signal level the two "switch-on" states (beta at Cz, theta
  at Fz) come out as candidates. The two mu-drop states are found but are too
  fragmented to count as sustained.
- At the two weaker levels no cortical state becomes a candidate: most task windows
  never cross the novelty cut-off.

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
  formats; the calibration rule against measurements from the real 2a files;
  both baselines and discovery with the veto on the simulated dataset.
- Tested on real data: preprocessing of BCI IV 2a (9 subjects, 95,659 windows)
  and PhysioNet (109 subjects, 344,870 windows), with the eyes-open and
  eyes-closed labels of both confirmed from the signal; both baselines on the
  six `train` subjects of 2a.
- Not tested: discovery and the veto on real data;
  `WindowStore.as_torch()`; the built-in 2a download (the mirror itself works
  with `curl`). PhysioNet subject 88 is recorded at 128 Hz and is resampled
  like the rest; add it to `datasets.eegmmi.exclude_subjects` to drop it.
