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
- `sim.blink_task_ratio` below 1 holds blinks back during a task and lets one
  out just after it. The eyes then behave differently in task and in rest
  without causing any planted state, which is the situation the eye-removal
  option below is for.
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
3. Rest model: a Gaussian on the rest embeddings, refitted on each session's own
   rest, as a new day's calibration would be.
4. Cluster every usable window (12 clusters, in coordinates whitened by the rest
   model), then keep as **states** the clusters that rarely occur during rest.
5. Score each state and run the veto.

`rest_ratio` is a cluster's share of rest windows over the overall share: 1
means it turns up in rest as often as anything does, 0 means never. A state
needs 0.5 or less.

Unlike the k-means baseline, discovery is not told how many states there are
or which windows are task.

**Why novelty is judged per cluster.** The first version (`--novelty window`)
kept only windows far from rest and clustered those. On BCI IV 2a it recovered
nothing: only 9 % of imagery windows crossed the cut-off against 5 % by chance,
and agreement with the classes was 0.01 where the k-means baseline reaches
0.17. Imagery shifts the signal by less than rest varies, so no single window
stands out, but a cluster that almost never appears during rest does.

A state is a **candidate** control state when it is all of:

| Property | Test | Columns |
| --- | --- | --- |
| Sustained | Median unbroken stretch of at least 3 s (three windows in a row) | `span_s` |
| Replicated | At least 10 separate stretches, in at least half the runs; in session 2 its share is within 0.5x-2x, it is still sustained and still rare in rest | `n_episodes`, `s2_share_ratio`, `s2_span_s`, `s2_rest_ratio` |
| Not vetoed | None of the checks below fires | `veto` |

`misses` names the sustained and replicated tests a state fails, by column.

The veto column lists which checks fired:

| Check | Fires when | Column |
| --- | --- | --- |
| `artifact` | Its windows show more eye, muscle or movement activity than the other windows of the same condition (level above 0.7) | `art_level`, `art_feature`, `art_ref` |
| `cleaning` | The state stops separating from rest once everything the artifact features explain is removed from the embedding (AUC below 0.7). Always includes the eye channels | `auc_clean` |
| `diffuse` | It never separated from rest in the first place | (saved as `auc_emb`) |
| `eye` | Its band-power pattern against rest is what eye activity would produce (above 0.7 on plain data, 0.35 on eye-cleaned data) | `eye_sim` |
| `spectrum` | Its largest difference from rest is above 30 Hz, not within 4-30 Hz | `hf_ratio` |
| `cue` | It lives in the windows right after cues (more than twice the base rate) | `cue_enrich` |

**The artifact check.** `art_level` is, for the worst artifact feature
(`art_feature`), the chance that a window of the state has a higher value than
a comparison window: 0.5 means no difference, 1 means always higher. Two
choices in it matter:

- *Compared with what* (`art_ref`). A state that occurs during tasks is
  compared with the other task windows, any other state with the other
  off-task windows. People blink, swallow and shift in the breaks, so "can
  artifact features tell this state from rest" mostly measures that habit: on
  BCI IV 2a the eye channels alone tell task from rest at 0.85, and the
  earlier version of this check, which compared with rest, vetoed every
  state. A state that fills more than 80 % of its condition is compared with
  rest, because too little else is left.
- *One-sided.* Only more artifact activity counts. A state with less of it
  than its comparison windows is not made of artifacts.

`auc_art_rest` (saved, not printed) is the earlier number: how well a
classifier on the same features tells the state from rest.

On the simulated data the level stays at 0.65 or below for every planted
cortical state and at 0.85 or above for every artifact state.

**The eye check** depends on the data. On plain data `eye_sim` is the
similarity of the state's pattern to the eye-movement run's. On eye-cleaned
data the eye-movement run is no use as a template (what is left in it after
cleaning is mostly not eye activity; `eye_run_peak` shows where it peaks), so
the state is compared with the eye activity that was subtracted, which can be
rebuilt exactly from the coefficients and the eye channels. `eye_sim` is then
the share of the state's pattern that the difference in subtracted eye
activity between the state and rest could account for, had some been left
behind. It is near 0 when the state and rest had the same eye activity, when
the difference is too small to matter, or when it points the other way. This
number has its own threshold, 0.35: in simulations with half the eye activity
left in, states made of it scored 0.52-0.87 and every other state 0.17 or
less. It is the weakest check: with three quarters left in it catches 7 of 12
such states, and the artifact check (through slow power) catches the rest.
`eye_run_sim` keeps the plain-data number for comparison.

`auc_eye_rest` is how well the eye channels alone tell the state from rest. It
is reported, never a veto. On eye-cleaned data the eye-channel features are
also left out of the artifact check (`--eye-veto on` puts them back): with the
eye activity already subtracted from the EEG, more of it during a state says
how the eyes behave, not what the state is made of.

The AUCs are cross-validated over 30 s blocks of time. (Holding out whole runs,
as the first version did, gave nonsense for states that live inside one
calibration run.)

The artifact features are deliberately taken from the EOG channels and from
outside 4-30 Hz (power above 30 Hz, power below 3 Hz, kurtosis). A feature
that touches the 4-30 Hz band "decodes" a genuine rhythm change and gets it
vetoed.

Per-subject columns:

| Column | Meaning |
| --- | --- |
| `auc_task_rest` | How well task windows can be told from rest windows at all in this embedding (uses timing, not classes). Near 0.5 means "novel against rest" has nothing to work with for this subject |
| `auc_task_rest_eye` | The same question put to the eye channels alone: do the eyes behave differently in task and in rest? |
| `eye_cleaned` | Whether the data went through eye removal |
| `eye_run_peak` | Band and electrode where the eye-movement run differs most from rest. Frontal and slow means eye activity; on eye-cleaned data anything else means the cleaning left none there |
| `state_share_task`, `state_share_rest` | Share of task windows, and of rest windows, that fall in a state |
| `rest_ratios` | The rest ratio of every cluster, sorted: shows how close the non-states came |
| `ari_s1`, `ari_s2` | Agreement with the hidden classes, on the same windows the baselines use. Labels, scoring only |
| `artifact_vetoed`, `task_kept` | Of the states that turned out to be artifacts, how many were vetoed; of those that turned out to be task, how many were not |

`peak` is the band and electrode where a state differs most from rest;
`top_tag` and `purity` say what it turned out to contain (labels, scoring only).

Thresholds are starting values: tune them on the `train` subjects with `--k`,
`--max-rest-ratio`, `--components` and `--min-run-s`, then freeze them before
running `--role test`.

On the simulated data (six subjects, default settings):

- Every jaw-clench state is vetoed, and every one of them was sustained and
  replicated. No cortical state is vetoed (8 of 8).
- Candidates: two per subject at the strongest signal level (0 dB), one in one
  of the two subjects at -6 dB, none at -12 dB. The mu-drop states are the
  ones still missed: found at 0 dB in one subject, too fragmented to count.
- Agreement with the planted classes: 0.75 and 0.48 at 0 dB, 0.14-0.29 below
  that. The k-means baseline gets 0.72, 0.28-0.52 and 0.12-0.22.

## How accurate is the veto?

Two ways to find out, neither needing class labels.

**On simulated data, where the truth is known.** The simulator has three
settings that make its eyes as troublesome as real ones:

```yaml
eog_regression_scale: 0.5   # with eog_regression: leave half the eye activity in
sim:
  eye_leak_gain: 4.0        # eye activity is 13-23 % of the 4-40 Hz variance at Fz, as in BCI IV 2a
  blink_task_ratio: 0.1     # blinks held back during tasks
```

`discover` prints, in its last row, how many states that turned out to be
artifacts were vetoed and how many that turned out to be planted cortical
states were kept. Over nine simulated datasets (default and strong eye
leakage, blinks held back or not, plain, eye-cleaned, half-cleaned and
quarter-cleaned), six subjects each:

| | Result |
| --- | --- |
| Artifact states vetoed (jaw clench, eye movements, and the windows at their edges) | 153 of 153 |
| Planted cortical states kept | 66 of 66 |
| Candidates that are planted cortical states | 42 of 42 |

**On real data, against the dataset's own marks.**

```bash
python -m eegstates artifact-check --dataset bnci2a
```

BCI IV 2a comes with a mark on every trial an expert judged contaminated.
`artifact-check` asks how well the artifact features find those trials. A
mark belongs to a whole trial and does not say where in it the artifact was,
so there are two ways of scoring:

| Columns | Scored on |
| --- | --- |
| `auc`, `level`, `feature` | The windows inside the task period, each on its own. A marked trial whose artifact fell outside them counts against the features unfairly |
| `auc_trial`, `level_trial`, `feature_trial` | The worst window anywhere in the trial, fixation and the seconds after the cue included |

The AUCs are cross-validated with whole trials held out (blank where a session
has fewer than 20 marked windows or 10 marked trials). The levels are the
one-sided score the veto uses and need no fitting. The last line pools every
session, scoring each with a classifier fitted on the others. This scores the
features, not the state-level veto, and the marks are one person's judgement
by eye, so it is a sanity check and not a ceiling. On the simulated data,
where the cued artifact trials are marked, every AUC is 1.00.

**On real data, with known states planted in.**

```bash
python -m eegstates prep --dataset bnci2a --plant --out-dir data/processed_planted
python -m eegstates discover --dataset bnci2a --out-dir data/processed_planted --results-dir results/discovery_planted
```

`--plant` adds a known signal to a random two thirds of each session's cued
trials, for the length of the task period, and renames those trials after it
(see `eegstates/plant.py`):

| Planted | What is added | The veto should |
| --- | --- | --- |
| `planted_beta_Cz` | A 20 Hz rhythm from a source under Cz, as strong as the session's own 4-40 Hz level there | Keep it |
| `planted_theta_Fz` | A 6 Hz rhythm from a source under Fz, likewise; a tenth of it reaches the eye channels | Keep it |
| `planted_jaw` | Jaw-muscle noise, 20-110 Hz, strongest at the temples | Veto it |
| `planted_eye` | Pieces of the session's own eye-movement run, replayed: into the eye channels, and into the EEG through the fitted leakage coefficients | Veto it |

Which trial gets which is random and unrelated to the trial's real class. The
planted copy needs its own `--out-dir`, like the eye-cleaned one, and the two
combine:

```bash
python -m eegstates prep --dataset bnci2a --plant --eog-regression --out-dir data/processed_planted_clean
python -m eegstates prep --dataset bnci2a --plant --eog-regression --eog-regression-scale 0.5 --out-dir data/processed_planted_half
```

With full eye removal the replayed eye movements are subtracted again
exactly, so `planted_eye` should leave no state behind; with the scale at 0.5
half of it stays in, which is the case the eye check for cleaned data is for.

On a planted dataset `discover` adds a table counted in windows, because a
state can hold several labels and a label can be spread over several states:

| Column | Meaning |
| --- | --- |
| `found` | Share of the planted windows that landed in any state |
| `kept`, `vetoed` | Share that landed in a state the veto let through, or in a vetoed one |
| `candidate` | Share that landed in a candidate |
| `right` | Of the windows that landed in a state, the share judged correctly |
| `subjects` | Subjects in which at least half its windows landed in a state |
| `checks` | Which checks fired on the states made mostly of it |

The veto judges states, not windows, and a planted trial still holds whatever
the brain was doing in it. So read `kept` for an artifact against the last
row, `(nothing planted)`: how often an ordinary cued trial lands in a kept
state. `<dataset>_<role>_fates.csv` has the same counts for every label.

Planting on top of the simulated dataset (strong eye leakage, blinks held
back, six subjects):

| Data | Planted brain windows in a state: kept | Planted artifact windows in a state: vetoed |
| --- | --- | --- |
| Plain | 552 of 552 | 707 of 729 (97 %) |
| Eye-cleaned | 587 of 587 | 364 of 366 (99 %; jaw only, the eye movements are subtracted) |
| Half-cleaned | 586 of 587 | 603 of 667 (90 %) |

Every planted jaw window landed in a vetoed state. The artifact windows that
landed in a kept state are replayed eye movements: 6 % of them on plain data
and 18 % on half-cleaned data, against 23-25 % for trials with nothing
planted, so no more often than an ordinary trial lands there. About a quarter
of the planted brain windows landed in no state at all, which is discovery
missing them, not the veto rejecting them.

## The encoder (Phase 2)

```bash
python -m eegstates encoder --dataset bnci2a --out-dir data/processed_clean
```

`eegstates/encoder.py` is the network the project is named for. It turns one
2 s window into one 128-number embedding:

| Stage | What it does |
| --- | --- |
| Per-electrode CNN | Four 1D convolutions over time, the same weights for every electrode, never across electrodes. 320 samples become 20 steps of 64 features per electrode |
| Graph layers | Each electrode is a node. Twice over, at every time step, a node adds in its neighbours' features |
| GRU | Runs over the 20 steps, per node |
| Attention over nodes | Weighs the electrodes and sums them into the embedding |

Electrodes stay separate until the graph layers, and the electrode layout
enters as a matrix (`distance_adjacency`: a Gaussian of scalp distance, scaled
to the cap's own spacing), not as a layer shape. So one set of weights runs
on any cap, and can be trained on the 64 electrodes of PhysioNet and used on
the 22 of BCI IV 2a.

For the ablations behind Gate A: `variant="cnn_only"` drops the graph layers,
`variant="gnn_only"` replaces the CNN with band power per electrode, and
`edges="correlation"` rebuilds the graph for each window from how alike the
electrodes' features are.

The `encoder` command builds all of these for a prepared dataset and pushes
real windows through them: electrode neighbours, parameter counts (86,209 for
the full model), embedding shape, and speed on your machine. The weights are
untrained; training is Phase 3. The tests check what the design promises: the
CNN never mixes electrodes, a change at one electrode reaches its neighbours
through the graph and no one else, and reordering the electrodes changes
nothing.

## Training the encoder and Gate A (Phase 3)

```bash
python -m eegstates pretrain --data eegmmi bnci2a@data/processed_clean
python -m eegstates pretrain --data eegmmi bnci2a@data/processed_clean --variant cnn_only
python -m eegstates pretrain --data eegmmi bnci2a@data/processed_clean --variant gnn_only
python -m eegstates probe --dataset bnci2a --out-dir data/processed_clean --models models/full_power_seed0.pt models/cnn_only_power_seed0.pt models/gnn_only_power_seed0.pt
```

**Training** uses no labels. Part of each window is hidden and the encoder
has to rebuild what was there. What it rebuilds is set by `--target`:

| `--target` | Rebuilds | |
| --- | --- | --- |
| `power` | How strong the rhythm is at the hidden places: log power in four frequency bands, per electrode, every tenth of a second | The default |
| `signal` | The raw signal, sample by sample | What the first models were trained on |
| `both` | Both, losses added | |

The default changed after the first real run. Trained on the raw signal for
three epochs, the full model rebuilt hidden electrodes well (0.70 explained)
and still probed at 0.54 on BCI IV 2a, below covariance features (0.65) and
below band power passed through an untrained graph (0.58). Imagery classes
differ in how strong a rhythm is over which part of the head; matching a
waveform sample by sample rewards getting the phase right instead.

One of three ways of hiding per window:

| Hidden | Why |
| --- | --- |
| A fifth of the electrodes, for the whole window | The only way back is through the neighbours, which is what the graph is for |
| 0.4 s in the middle, on every electrode | Filling a gap in time |
| The last 0.5 s, on every electrode | Forecasting the next stretch from the current one |

`--data` takes dataset names, or `name@folder` for one prepared somewhere
else; batches are drawn from each in proportion to its size, and each dataset
brings its own electrode graph. For a dataset with two recording days only
the first is trained on. Each epoch prints `explained` on held-out subjects,
per way of hiding: 0 is what guessing the mean gets, 1 is a perfect rebuild.
For power the mean is per band, so knowing that slow rhythms are stronger
than fast ones earns nothing. A power frame is half a second long, so next to
a hidden span or the hidden future it overlaps signal the encoder can see;
only hidden electrodes are hidden completely. Checkpoints go to
`models/<variant>_<target>_seed<seed>.pt` (not committed), with a `.json` beside each
holding the settings and the training history. The ablation variants are
widened to the full model's parameter count (within 2 %).

**The probe** is Gate A. The encoder is frozen; per subject a linear
classifier is fitted on the first day's task windows and tested on the
second day's. It reads each electrode's features averaged over the window.
Besides the checkpoints it scores, through the same classifier, every design
with untrained weights and covariance features. The untrained rows say what a
design gives before any training; for `gnn_only` that is its band-power
input, which is already a good feature. A trained model has earned something
only by what it adds over its own untrained row. Gate A
passes if the full model beats both ablations; whether it beats covariance
features says whether the encoder has earned its place at all.

Not trained yet: the encoder's last two layers, which weigh the electrodes
and squeeze them into one 128-number embedding. Rebuilding hidden signal
never passes through them, and as built a node does not know where on the
head it sits. Discovery needs that embedding, so both are the next step.

On the simulated data, after 80 training steps, the probe reads:

| Model | Trial accuracy |
| --- | --- |
| Untrained full, untrained cnn_only | 0.24, 0.25 (chance) |
| Full, rebuilding the signal | 0.36 |
| Full, rebuilding both | 0.47 |
| cnn_only, rebuilding power | 0.60 |
| Full, rebuilding power | 0.63 |
| gnn_only, rebuilding power | 0.64 |
| Untrained gnn_only | 0.67 |
| Covariance features | 0.74 |

Rebuilding power nearly doubles what the full model learns about the classes
in the same number of steps, and the graph adds a little over no graph. It
does not yet beat band power taken directly, let alone covariance features.

## Where discovery loses the classes

```bash
python -m eegstates parity --dataset bnci2a --out-dir data/processed_clean
```

The k-means baseline and discovery start from the same covariance features,
yet the baseline's clusters agree with the hidden classes far better (0.18
against 0.03 on BCI IV 2a). `parity` walks from one to the other a step at a
time and scores each step the same way, on the pure task windows of both
sessions:

| Step | What changes |
| --- | --- |
| 1 baseline | Scaler and PCA fitted on the task windows; k-means with as many clusters as classes, fitted on the task windows |
| 2 PCA on all windows | The embedding is fitted on every window, as discovery's is |
| 3 rest whitening | Distances are measured relative to how rest varies |
| 4 fit on non-rest | The clusters are fitted on every window that is not rest |
| 5 fit on all windows | ... and on the rest windows too |
| 6 12 clusters | Discovery's cluster count: these are discovery's clusters |
| 7 states only | Only clusters that are rare in rest count. This is what discovery reports |

Step 7 is then repeated with the "rare in rest" test changed and the clusters
left alone: a looser limit (0.75 and 1.0 in place of 0.5), and rest counted
only in the calibration runs or only between trials. A last table lists
discovery's clusters with their largest class and how common each is in the
two kinds of rest (`results/parity/<dataset>_<role>_clusters.csv`).

The step where the agreement drops is the one to fix. On BCI IV 2a (six
training subjects, eye-cleaned) the first six steps cost little (ARI 0.18 to
0.14 on the first session, 0.15 to 0.15 on the second) and step 7 costs
nearly everything (0.03): discovery's clusters hold the classes, and the
"rare in rest" test drops them. `ami` (adjusted mutual
information) suffers less than ARI from there being more clusters than
classes; "baseline, 12 clusters" shows what the cluster count alone costs.
This is a measurement that uses the class labels. It changes nothing in
discovery. On the simulated data the drop is at step 7 (0.46 to 0.32).

## Is the time between trials really rest?

```bash
python -m eegstates rest-check --dataset bnci2a --out-dir data/processed_clean
```

Discovery calls a cluster a state when it is rare in rest, and in a cued
recording most rest is the few seconds between one task and the next.
`rest-check` measures two things that could make that a poor stand-in for
rest, on discovery's own clusters. It uses the class labels, for scoring only.

| Column | Agreement between a window's cluster and ... | Read it as |
| --- | --- | --- |
| `task` | Its own class, for task windows | The most there is to linger |
| `after` | The class of the trial just before, for rest windows between trials | Lingering, if above `before` |
| `before` | The class of the trial that comes next | The chance level: classes come in random order |
| `drift_task`, `drift_rest` | The run the window is in | Drift over the session, if above 0 |

Agreement is adjusted mutual information (0 = none). A second table gives
`after` and `before` by how long after the task the window starts. On the
simulated data, where nothing lingers, `after` and `before` are both 0.02.

On BCI IV 2a (six training subjects, eye-cleaned): `after` is 0.04 against a
chance level of 0.01 and a `task` value of 0.17, and most of it is one
subject, so little lingers. `drift_task` is 0.11 on average and 0.13-0.26 in
three subjects, as large as their class agreement: there, clusters follow the
clock as much as the class.

`--recentre run` (on `discover`, `parity` and `rest-check`) is the answer to
drift: the features are measured from each run's own rest windows instead of
the whole session's, so a slow change between runs drops out. It is off by
default. On the simulated data, which has no drift within a session, it
changes little up to discovery's clusters and costs some agreement at the
last step (0.49 to 0.36 on two subjects).

`--rest block` (on `discover`, `parity` and `rest-check`) judges states against
the recording's own rest block alone (eyes open, before the trials) instead of
every idle window. It is off by default, for a reason the simulation makes
plain: the block is one unbroken minute or two, its windows overlap and
resemble each other, so they fall into a few clusters and nearly every other
cluster then counts as rare in rest (63 of 72 clusters on the simulated data,
against 20 with every idle window). The test stops testing. The candidates
and the veto's verdicts were unchanged there (5 candidates either way), since
the other tests still apply. A session whose block has fewer than 100 windows
falls back to every idle window.

## Eye removal

```bash
python -m eegstates prep --dataset bnci2a --eog-regression --out-dir data/processed_clean
python -m eegstates discover --dataset bnci2a --out-dir data/processed_clean --results-dir results/discovery_clean
```

`--eog-regression` subtracts eye activity from the EEG before anything else
and writes a second copy of the dataset. It needs its own `--out-dir`; `prep`
refuses to mix the two in one folder. Every other command reads the cleaned
copy when given the same `--out-dir`.

Per session, a least-squares fit on the eye-movement calibration run measures
how strongly each of the eye (EOG) channels shows up in each EEG channel
(0.5-30 Hz, where eye activity is strongest). That weighted sum of the eye
channels is then subtracted from every run, in both copies. The eye channels
themselves stay in the wide-band copy. Sessions without eye channels are left
as they are, with a warning.

`prep` logs, per session, how much of the 4-40 Hz variance went with the eyes
at the worst channel and at the median one, measured on the trial runs, which
the fit never saw. `meta.json` holds the full report under `eog_regression`:
the coefficients, the share removed per channel (`removed_enc`), and each
channel's largest correlation with an eye channel before and after
(`corr_before`, `corr_after`).

On eye-cleaned data the veto treats the eye channels differently: see the
artifact and eye checks in the discovery section.

Limits: the eye channels also pick up some frontal brain activity, so a little
frontal EEG is subtracted too; and only what is linear in the eye channels is
removed.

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
  both baselines and discovery with the veto on the simulated dataset; eye
  removal on the simulated dataset, where it harms no planted state, and
  with and without blinks held back during tasks: 5 candidates in each of the
  four combinations, all planted cortical states, and every jaw-clench state
  vetoed. (Comparing with rest instead, blinks held back cost 4 of the 5.)
- Tested on real data: preprocessing of BCI IV 2a (9 subjects, 95,659 windows)
  and PhysioNet (109 subjects, 344,870 windows), with the eyes-open and
  eyes-closed labels of both confirmed from the signal; both baselines and
  cluster-level discovery and eye removal on the six `train` subjects of 2a
  (class agreement of the baseline and the task-versus-rest separation both
  survive eye removal; two candidates on the eye-cleaned data, one a beta
  state over C3 during imagery, one eyes-closed alpha); `artifact-check` per
  window on the same subjects (mean AUC 0.68).
- Not tested: the encoder on the 64-electrode PhysioNet layout with real
  files (its electrode names are looked up in any letter case, but only the
  22-electrode layout was run); planting on real recordings (it runs through the 2a loader on
  made-up files in the real format; its results above are on simulated
  recordings);
  `WindowStore.as_torch()`; the built-in 2a download (the mirror itself works
  with `curl`). PhysioNet subject 88 is recorded at 128 Hz and is resampled
  like the rest; add it to `datasets.eegmmi.exclude_subjects` to drop it.
