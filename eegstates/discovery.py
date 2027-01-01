"""Phase 4: discover candidate control states, on hand-made features.

Per subject, everything is fitted on the first session and applied frozen to
the second:

  1. Embed every window: covariance -> tangent space (recentred on that
     session's own rest) -> standardize -> PCA.
  2. Leave out windows touching the first second after a cue.
  3. Rest model: a Gaussian (Ledoit-Wolf covariance) on the rest embeddings,
     refitted on each session's own rest, as a new day's calibration would be.
  4. Find states that are novel against rest. Two ways (DiscoveryConfig.novelty):
       "cluster"  Cluster every usable window, in coordinates whitened by the
                  rest model, then keep the clusters that rarely occur during
                  rest (rest_ratio: the cluster's share of rest windows over
                  the overall share). A small but consistent shift away from
                  rest is invisible one window at a time and plain at the
                  level of a cluster.
       "window"   Keep the windows whose distance from rest exceeds a
                  percentile of held-back rest windows, and cluster those.
                  Only finds states that are obvious in every single window.
  5. Score each state:
       sustained   it comes in unbroken stretches (median stretch >= min_run_s)
       replicated  many separate stretches, spread over the recording's runs,
                   and in session 2 it is still there, still sustained and
                   still rare during rest
  6. Artifact veto, five checks (see veto_checks).

Eye-cleaned data (prep --eog-regression) changes two things in the veto. The
eye channels stop counting towards the "artifact" check and are only reported
(auc_eye_rest): once eye activity has been subtracted from the EEG, more or
less of it during a state says how the eyes behave, not what the state is made
of. And the "eye" check compares the state with the eye activity that was
subtracted, which is known exactly, instead of with the eye-movement run.

A state that is sustained, replicated and not vetoed is a candidate control
state. Cue timing and the rest/task flags are used; class labels never are,
except afterwards to score the result (top_tag, purity, ari_*).

What the hand-made features stand in for is the encoder of Phases 2-3. The
rest of this file should not need to change when it arrives.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .artifacts import artifact_features
from .baselines import sessions_of, subjects_with_role
from .features import BANDS, band_power, covariances, tangent_space
from .store import WindowStore

log = logging.getLogger(__name__)

TASK_KINDS = ("imagery", "movement", "artifact")
REST = -1


@dataclass
class DiscoveryConfig:
    novelty: str = "cluster"             # "cluster" or "window"; see the module docstring
    n_components: int = 20
    k: int | None = None                 # None: k_all in cluster mode, silhouette in window mode
    k_all: int = 12                      # cluster mode: clusters over all windows, rest included
    max_rest_ratio: float = 0.5          # cluster mode: a state occurs in rest at most this often, relatively
    min_cluster_size: int = 30
    novelty_percentile: float = 95.0     # window mode
    k_range: tuple[int, int] = (2, 8)    # window mode
    block_s: float = 30.0                # cross-validation holds out blocks of this length
    min_run_s: float = 3.0               # a 2 s window alone is not "sustained"
    min_episodes: int = 10
    min_run_coverage: float = 0.5
    occupancy_ratio: tuple[float, float] = (0.5, 2.0)
    veto_auc: float = 0.7
    # Artifact check: a state is compared with the other windows of its own
    # condition (task or off-task), unless it fills more than this share of
    # that condition, in which case there is too little left and rest is used.
    max_home_share: float = 0.8
    eye_similarity: float = 0.7          # eye check on plain data (a similarity to the eye-movement run)
    # Eye check on eye-cleaned data, where eye_sim is a different quantity (see
    # veto_checks). Set from simulations with realistic eye leakage and half of it
    # left in: states made of leftover eye activity scored 0.52-0.87, every other
    # state 0.17 or less. This is the midpoint of that gap.
    eye_explained: float = 0.35
    cue_enrichment: float = 2.0
    # Do the eye channels count in the "artifact" check?
    # "auto": yes, unless the data went through eye removal. "on" / "off" force it.
    eye_veto: str = "auto"
    # What "rest" the features are measured from: the whole session's, or each
    # run's own (see recentred_tangent).
    recentre: str = "session"
    # What states are judged against: every idle window, or only the recording's
    # own rest block (see Session.rest).
    rest_source: str = "all"
    seed: int = 0


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

MIN_REST_BLOCK = 100     # windows; 100 windows at 0.5 s steps is about 50 s of rest


@dataclass
class Session:
    name: str
    windows: pd.DataFrame
    tangent: np.ndarray                  # (n, features), recentred on this session's rest
    bandpower: np.ndarray                # (n, bands * channels), encoder copy
    artifacts: np.ndarray | None         # (n, artifact features), wide-band copy
    high_power: np.ndarray | None        # (n, channels) log power above 30 Hz
    eeg_names: list[str]
    step_s: float
    length_s: float
    artifact_names: tuple[str, ...] = ()
    eye_cleaned: bool = False            # eye activity was subtracted in preprocessing
    leak_power: np.ndarray | None = None  # (n, bands * channels) log power of what was subtracted
    rest_source: str = "all"

    @property
    def eye_columns(self) -> np.ndarray:
        """Which artifact features come from the eye channels."""
        return np.array([n.startswith("eog_") for n in self.artifact_names], dtype=bool)

    @property
    def use(self) -> np.ndarray:
        return ~self.windows["post_cue"].to_numpy()

    @property
    def idle(self) -> np.ndarray:
        """Every window with no task in it, eyes open: the rest block before the
        trials and the gaps between them."""
        w = self.windows
        return (w["task_free"] & (w["label"] != "eyes_closed")).to_numpy()

    @property
    def rest_block(self) -> np.ndarray:
        """The recording's own rest block: eyes open, before any trial."""
        return self.idle & (self.windows["trial"] < 0).to_numpy()

    @property
    def rest(self) -> np.ndarray:
        """What states are judged against (DiscoveryConfig.rest_source).

        "all":   every idle window. In a cued recording about 85 % of these are
                 the few seconds between one task and the next.
        "block": the rest block only. A session whose block has fewer than
                 MIN_REST_BLOCK windows falls back to "all".
        """
        if self.rest_source == "block" and self.rest_block.sum() >= MIN_REST_BLOCK:
            return self.rest_block
        return self.idle

    @property
    def in_task(self) -> np.ndarray:
        """Windows that lie mostly inside a cued task, pure or not."""
        w = self.windows
        return ((w["trial"] >= 0) & w["kind"].isin(TASK_KINDS)).to_numpy()

    @property
    def task(self) -> np.ndarray:
        w = self.windows
        return ((w["trial"] >= 0) & w["pure"] & ~w["post_cue"] & w["kind"].isin(TASK_KINDS)).to_numpy()

    def blocks(self, block_s: float) -> tuple[np.ndarray, np.ndarray]:
        """(block id per window, windows safe to use) for cross-validation.

        A block is a stretch of one run. Whole runs cannot be the unit: a state
        from a calibration run sits inside a single run, and a classifier tested
        on that run would have seen no example of it. The first windows of each
        block are set aside so no window overlaps one in the block before.
        """
        w = self.windows
        start = w["start_s"].to_numpy()
        ids = (w["run"].astype(str) + "_" + (start // block_s).astype(int).astype(str)).to_numpy()
        clear = (start % block_s) >= self.length_s - self.step_s - 1e-9
        return ids, clear


def recentred_tangent(cov: np.ndarray, rest: np.ndarray, runs: np.ndarray, recentre: str = "session",
                      min_rest: int = 30) -> np.ndarray:
    """Tangent-space vectors of the windows, measured from rest.

    "session": one reference for the session, the mean covariance of its rest
               windows.
    "run":     one per run, the mean covariance of that run's own rest windows.
               Over a 45-minute session the signal drifts (electrode gel dries,
               the subject tires), and clusters then follow the clock as much
               as the brain. A reference from the same few minutes takes that
               out. A run with fewer than `min_rest` rest windows uses the
               session's reference.
    Only the rest/task flags are used, never a class label.
    """
    if recentre not in ("session", "run"):
        raise ValueError("recentre must be 'session' or 'run'")
    whole = cov[rest].mean(axis=0)
    if recentre == "session":
        return tangent_space(cov, reference=whole)[0]
    out = None
    for run in pd.unique(runs):
        mine = runs == run
        own = mine & rest
        t = tangent_space(cov[mine], reference=cov[own].mean(axis=0) if own.sum() >= min_rest else whole)[0]
        out = np.empty((len(cov), t.shape[1])) if out is None else out
        out[mine] = t
    return out


def load_session(store: WindowStore, subject: str, session: str, chunk: int = 1000,
                 recentre: str = "session", rest_source: str = "all") -> Session:
    sel = store.select(f"subject == '{subject}' and session == '{session}'")
    if len(sel) == 0:
        raise ValueError(f"no windows for subject {subject} session {session}")
    meta, w = sel.meta(), sel.windows
    cov, bp = [], []
    for i in range(0, len(sel), chunk):
        x = sel.batch(range(i, min(i + chunk, len(sel))))
        cov.append(covariances(x))
        bp.append(band_power(x, sel.sfreq()))
    cov = np.concatenate(cov)
    rest = (w["task_free"] & (w["label"] != "eyes_closed")).to_numpy()
    if rest.sum() < 50:
        raise ValueError(f"subject {subject} session {session}: only {rest.sum()} rest windows")
    tangent = recentred_tangent(cov, rest, w["run"].astype(str).to_numpy(), recentre)

    art, high, art_names, leak = None, None, (), None
    if meta["wide_channels"]:
        wide = sel.select(copy="wide")
        parts = [artifact_features(wide.batch(range(i, min(i + chunk, len(wide)))), wide.sfreq(),
                                   meta["eeg_names"], meta["eog_names"], meta["ch_pos_m"])
                 for i in range(0, len(wide), chunk)]
        art = np.concatenate([p[0] for p in parts])
        high = np.concatenate([p[2] for p in parts])
        art_names = tuple(parts[0][1])
        if meta.get("eog_regression"):
            leak = leak_band_power(wide, meta)
    if rest_source not in ("all", "block"):
        raise ValueError("rest_source must be 'all' or 'block'")
    out = Session(session, w, tangent, np.concatenate(bp), art, high, meta["eeg_names"],
                  float(meta["window"]["step_s"]), float(meta["window"]["length_s"]),
                  artifact_names=art_names, eye_cleaned=bool(meta.get("eog_regression")),
                  leak_power=leak, rest_source=rest_source)
    if rest_source == "block" and out.rest_block.sum() < MIN_REST_BLOCK:
        log.warning("%s sub-%s ses-%s: the rest block has only %d windows; judging against every idle window",
                    store.dataset, subject, session, int(out.rest_block.sum()))
    return out


def leak_band_power(wide: WindowStore, meta: dict) -> np.ndarray:
    """Per window, the log band power of the eye activity that preprocessing
    subtracted, in the encoder copy's band, reference and units.

    The subtracted signal is coef @ EOG. Both are on disk (the coefficients in
    meta.json, the eye channels in the wide-band copy), so it can be rebuilt.
    """
    n_eeg = len(meta["eeg_names"])
    coef = np.array(meta["eog_regression"]["coef"])
    scale = np.array(meta["norm"]["scale_uv"])
    enc, w = meta["encoder_copy"], wide.windows
    out = np.empty((len(w), len(BANDS) * n_eeg))
    for run, idx in w.groupby("run").indices.items():
        row = w.iloc[idx[0]]
        arr = wide._array(row.subject, row.session, run)
        sfreq = wide.sfreq(int(idx[0]))
        sos = butter(4, [enc["l_freq"], enc["h_freq"]], btype="band", fs=sfreq, output="sos")
        leak = coef @ sosfiltfilt(sos, np.asarray(arr[n_eeg:], dtype=float), axis=1)
        leak = (leak - leak.mean(axis=0, keepdims=True)) / scale[:, None]
        n = int(round(meta["window"]["length_s"] * sfreq))
        starts = np.minimum(np.round(w["start_s"].to_numpy()[idx] * sfreq).astype(int), arr.shape[1] - n)
        out[idx] = band_power(np.stack([leak[:, a: a + n] for a in starts]), sfreq)
    return out


# ----------------------------------------------------------------------------
# model: embedding, rest model, clusters
# ----------------------------------------------------------------------------

def fit_rest(z: np.ndarray, s: Session, percentile: float) -> tuple[LedoitWolf, float]:
    """Gaussian rest model and its novelty cut-off (a squared Mahalanobis distance).

    Every fifth block of rest windows is held back to set the cut-off; blocks,
    because neighbouring windows overlap.
    """
    rest_idx = np.flatnonzero(s.rest & s.use)
    held = (np.arange(len(rest_idx)) // 20) % 5 == 4
    rest = LedoitWolf().fit(z[rest_idx[~held]])
    return rest, float(np.percentile(rest.mahalanobis(z[rest_idx[held]]), percentile))


def whiten(z: np.ndarray, rest: LedoitWolf) -> np.ndarray:
    """Coordinates in which rest is a unit sphere at the origin (so squared length
    is the squared Mahalanobis distance from rest)."""
    return (z - rest.location_) @ np.linalg.cholesky(rest.precision_)


def rest_ratios(s: Session, raw: np.ndarray, k: int) -> np.ndarray:
    """Per cluster: its share of rest windows over the overall share. 1 means it
    occurs in rest as often as anything does; near 0 means it almost never does."""
    use, rest = s.use, s.rest & s.use
    base = rest.sum() / use.sum()
    out = np.full(k, np.nan)
    for c in range(k):
        member = (raw == c) & use
        if member.any():
            out[c] = (member & rest).sum() / member.sum() / base
    return out


@dataclass
class Applied:
    assign: np.ndarray        # state per window, REST where there is none
    raw: np.ndarray           # cluster per window before deciding which clusters are states
    z: np.ndarray             # embedding
    d2: np.ndarray            # squared Mahalanobis distance from rest
    cutoff: float


@dataclass
class Model:
    embed: object
    rest: LedoitWolf
    cutoff: float
    kmeans: KMeans | None
    percentile: float
    mode: str
    states: frozenset[int]    # the clusters that count as states

    @property
    def k(self) -> int:
        return 0 if self.kmeans is None else self.kmeans.n_clusters

    def apply(self, s: Session, refit_rest: bool = False) -> Applied:
        """refit_rest: fit the rest model on this session's own rest windows, as a
        new day's calibration would. The embedding and the clusters stay frozen."""
        z = self.embed.transform(s.tangent)
        rest, cutoff = fit_rest(z, s, self.percentile) if refit_rest else (self.rest, self.cutoff)
        d2 = rest.mahalanobis(z)
        raw = np.full(len(z), REST)
        if self.kmeans is not None and self.mode == "cluster":
            raw = self.kmeans.predict(whiten(z, rest))
        elif self.kmeans is not None:
            novel = d2 > cutoff
            raw[novel] = self.kmeans.predict(z[novel])
        assign = np.where(np.isin(raw, list(self.states)), raw, REST)
        return Applied(assign, raw, z, d2, cutoff)


def fit_model(s: Session, cfg: DiscoveryConfig) -> Model:
    if cfg.novelty not in ("cluster", "window"):
        raise ValueError("novelty must be 'cluster' or 'window'")
    use = s.use
    n_comp = min(cfg.n_components, s.tangent.shape[1], int(use.sum()) - 1)
    embed = make_pipeline(StandardScaler(), PCA(n_comp, random_state=cfg.seed)).fit(s.tangent[use])
    z = embed.transform(s.tangent)
    rest, cutoff = fit_rest(z, s, cfg.novelty_percentile)

    if cfg.novelty == "cluster":
        k = cfg.k or cfg.k_all
        u = whiten(z, rest)
        kmeans = KMeans(k, n_init=10, random_state=cfg.seed).fit(u[use])
        raw = kmeans.predict(u)
        ratio = rest_ratios(s, raw, k)
        size = np.array([((raw == c) & use).sum() for c in range(k)])
        states = frozenset(int(c) for c in range(k)
                           if size[c] >= cfg.min_cluster_size and ratio[c] <= cfg.max_rest_ratio)
        return Model(embed, rest, cutoff, kmeans, cfg.novelty_percentile, "cluster", states)

    novel = (rest.mahalanobis(z) > cutoff) & use
    kmeans = None
    if novel.sum() >= 50:
        zn = z[novel]
        k = cfg.k
        if k is None:
            rng = np.random.default_rng(cfg.seed)
            sample = zn[rng.choice(len(zn), min(len(zn), 3000), replace=False)]
            scores = {}
            for cand in range(cfg.k_range[0], cfg.k_range[1] + 1):
                labels = KMeans(cand, n_init=5, random_state=cfg.seed).fit_predict(sample)
                scores[cand] = silhouette_score(sample, labels)
            k = max(scores, key=scores.get)
        kmeans = KMeans(k, n_init=10, random_state=cfg.seed).fit(zn)
    states = frozenset(range(0 if kmeans is None else kmeans.n_clusters))
    return Model(embed, rest, cutoff, kmeans, cfg.novelty_percentile, "window", states)


def episodes(s: Session, assign: np.ndarray) -> pd.DataFrame:
    """Unbroken stretches of windows in the same state: (cluster, run, n, span_s).

    Every window counts here, including those right after a cue that were left
    out of fitting: persistence is about whether the state holds through a
    trial, and the cue-lock check deals with states that only exist at the cue.
    A stretch of n windows covers (n - 1) * step + window length seconds.
    """
    rows = []
    runs = s.windows["run"].to_numpy()
    starts = s.windows["start_s"].to_numpy()
    cur, n, prev_run, prev_start = None, 0, None, None
    for i in range(len(runs)):
        joined = (cur == assign[i] and runs[i] == prev_run
                  and abs(starts[i] - prev_start - s.step_s) < 1e-6)
        if not joined:
            if cur is not None:
                rows.append((cur, prev_run, n))
            cur, n = assign[i], 0
        n += 1
        prev_run, prev_start = runs[i], starts[i]
    if cur is not None:
        rows.append((cur, prev_run, n))
    out = pd.DataFrame(rows, columns=["cluster", "run", "n"])
    out["span_s"] = (out["n"] - 1) * s.step_s + s.length_s
    return out


# ----------------------------------------------------------------------------
# veto
# ----------------------------------------------------------------------------

def cv_auc(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int, cap: int = 2000,
           min_class: int = 20) -> float:
    """Cross-validated AUC of a linear classifier. `groups` are held out together
    (blocks of time, see Session.blocks). NaN when a class is too small."""
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:cap] for c in (0, 1)])
    x, y, groups = x[keep], y[keep], groups[keep]
    if min((y == 0).sum(), (y == 1).sum()) < min_class:
        return float("nan")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    both = [g for g in np.unique(groups) if len(np.unique(y[groups == g])) == 2]
    try:
        if len(both) < 2:
            raise ValueError("too few blocks holding both classes")
        cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
        p = cross_val_predict(clf, x, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    except ValueError:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        p = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def eye_counts(s: Session, cfg: DiscoveryConfig) -> bool:
    """Whether eye-channel features take part in the veto for this session."""
    if cfg.eye_veto not in ("auto", "on", "off"):
        raise ValueError("eye_veto must be auto, on or off")
    return cfg.eye_veto == "on" or (cfg.eye_veto == "auto" and not s.eye_cleaned)


def comparison_windows(s: Session, member: np.ndarray, cfg: DiscoveryConfig) -> tuple[np.ndarray, np.ndarray, str]:
    """(the state's windows, the windows to compare them with, what those are).

    A state is compared with the other windows of the condition it mostly lives
    in: other task windows for a state that occurs during tasks, other off-task
    windows (breaks, fixation, calibration runs) otherwise. People blink, swallow
    and shift in the breaks, so a comparison across conditions measures that
    habit, not the state. A state that fills nearly its whole condition leaves
    too little to compare with, and is compared with rest.
    """
    use, in_task = s.use, s.in_task
    if (member & in_task).sum() >= 0.5 * member.sum():
        home, name = in_task & use, "task"
    else:
        home, name = ~in_task & use, "off-task"
    inside = member & home
    if inside.sum() > cfg.max_home_share * home.sum():
        return member, s.rest & use & ~member, "rest"
    return inside, home & ~member, name


def artifact_level(features: np.ndarray, names: list[str], member: np.ndarray,
                   reference: np.ndarray, min_n: int = 20) -> tuple[float, str]:
    """How much more artifact activity the state's windows show than the reference
    windows: (level, the feature it comes from).

    Per feature, the level is the chance that a window of the state has a higher
    value than a reference window (an AUC: 0.5 means no difference, 1 means
    always higher). The largest over the features is returned.

    One-sided on purpose. A state with *less* artifact activity than its
    reference is not made of artifacts, and a classifier, which cannot tell the
    two directions apart, would veto it all the same.
    """
    if member.sum() < min_n or reference.sum() < min_n:
        return float("nan"), ""
    y = np.r_[np.ones(int(member.sum())), np.zeros(int(reference.sum()))]
    best, best_name = -1.0, ""
    for j, name in enumerate(names):
        a, b = features[member, j], features[reference, j]
        if name.startswith("eog_mean_"):        # signed gaze direction: distance from the usual gaze
            centre = np.median(b)
            a, b = np.abs(a - centre), np.abs(b - centre)
        level = roc_auc_score(y, np.r_[a, b])
        if level > best:
            best, best_name = float(level), name
    return best, best_name


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def veto_checks(s: Session, assign: np.ndarray, z: np.ndarray, cluster: int, cfg: DiscoveryConfig) -> dict:
    """The five checks for one cluster. A check that cannot be computed is NaN
    and does not veto.

    1 artifact    its windows show more eye, muscle or movement activity than the
                  other windows of the same condition (art_level > veto_auc; see
                  comparison_windows and artifact_level). art_feature names the
                  feature, art_ref the comparison. On eye-cleaned data the
                  eye-channel features are left out (DiscoveryConfig.eye_veto).
                  Reported alongside, not used: how well a classifier on the same
                  features tells the state from rest (auc_art_rest), and on the eye
                  channels alone (auc_eye_rest).
    2 cleaning    the cluster separates from rest in the embedding (auc_emb), but no
                  longer does once everything the artifact features can linearly
                  explain is removed from it (auc_clean < veto_auc). Always uses every
                  artifact feature, eye channels included. A cluster that never
                  separated is marked "diffuse": windows that are unusual without
                  being unusual in the same way.
    3 eye         its band-power pattern against rest is what eye activity would
                  produce.
                  Plain data: similarity to the eye-movement run's pattern
                  (eye_sim > eye_similarity).
                  Eye-cleaned data: the share of the pattern that the difference in
                  subtracted eye activity between the state and rest could account
                  for, if as much again had been left behind (as a correlation;
                  eye_sim > eye_explained). Near 0 when the state and rest had the
                  same eye activity, or when the difference points the other way.
                  eye_run_sim keeps the plain-data number for comparison.
    4 spectrum    its largest difference from rest is above 30 Hz, not in 4-30 Hz
                  (hf_ratio > 1)
    5 cue lock    it lives in the windows right after cues (cue_enrich > cue_enrichment)
    """
    use, rest = s.use, s.rest & s.use
    member = (assign == cluster) & use
    blocks, clear = s.blocks(cfg.block_s)
    out = dict(art_level=np.nan, art_feature="", art_ref="", auc_art_rest=np.nan, auc_eye_rest=np.nan,
               auc_emb=np.nan, auc_clean=np.nan, eye_sim=np.nan, eye_run_sim=np.nan, hf_ratio=np.nan,
               cue_enrich=np.nan)

    def auc(features, a, b):
        idx = np.flatnonzero((a | b) & clear)
        return cv_auc(features[idx], a[idx].astype(int), blocks[idx], cfg.seed)

    out["auc_emb"] = auc(z, member, rest)
    if s.artifacts is not None:
        eye = s.eye_columns if len(s.artifact_names) else np.zeros(s.artifacts.shape[1], dtype=bool)
        counted = np.ones_like(eye) if eye_counts(s, cfg) else ~eye
        names = [n for n, c in zip(s.artifact_names or [""] * len(eye), counted) if c]
        inside, reference, out["art_ref"] = comparison_windows(s, member, cfg)
        out["art_level"], out["art_feature"] = artifact_level(s.artifacts[:, counted], names, inside, reference)
        out["auc_art_rest"] = auc(s.artifacts[:, counted], member, rest)
        if eye.any():
            out["auc_eye_rest"] = auc(s.artifacts[:, eye], member, rest)
        art = StandardScaler().fit_transform(s.artifacts[use])     # every feature, eye channels included
        residual = np.zeros_like(z)
        residual[use] = z[use] - Ridge(alpha=1.0).fit(art, z[use]).predict(art)
        out["auc_clean"] = auc(residual, member, rest)

    n_ch = len(s.eeg_names)
    pattern = s.bandpower[member].mean(axis=0) - s.bandpower[rest].mean(axis=0)
    eyes = (s.windows["label"] == "eye_movements").to_numpy() & use
    if eyes.sum() >= 20:
        out["eye_run_sim"] = _cosine(pattern, s.bandpower[eyes].mean(axis=0) - s.bandpower[rest].mean(axis=0))
    if s.leak_power is None:
        out["eye_sim"] = out["eye_run_sim"]
    else:
        # What the subtracted eye activity would add to each band and channel, in
        # the state and in rest, on top of the cleaned rest signal.
        base = np.exp(s.bandpower[rest]).mean(axis=0)
        leak = (np.log1p(np.exp(s.leak_power[member]).mean(axis=0) / base)
                - np.log1p(np.exp(s.leak_power[rest]).mean(axis=0) / base))
        scale = float(np.clip(pattern @ leak / (leak @ leak + 1e-12), 0.0, 1.0))
        left = np.sum((pattern - scale * leak) ** 2) / (pattern @ pattern + 1e-12)
        out["eye_sim"] = float(np.sqrt(max(0.0, 1.0 - left)))
    in_band = [i for i, (lo, hi) in enumerate(BANDS.values()) if hi <= 30.0]
    in_peak = np.abs(pattern.reshape(len(BANDS), n_ch)[in_band]).max()
    if s.high_power is not None:
        high_peak = np.abs(s.high_power[member].mean(axis=0) - s.high_power[rest].mean(axis=0)).max()
        # Only a real change above 30 Hz counts (at least +50 % or -33 % in power);
        # otherwise this is a ratio of two noise-sized numbers.
        out["hf_ratio"] = float(high_peak / (in_peak + 1e-12)) if high_peak > np.log(1.5) else 0.0

    post = s.windows["post_cue"].to_numpy()
    if post.any():
        share = post[assign == cluster].mean()
        out["cue_enrich"] = float(share / post.mean())

    out["peak"] = peak_name(pattern, s.eeg_names)
    reasons = []
    if out["art_level"] > cfg.veto_auc:
        reasons.append("artifact")
    if out["auc_emb"] < cfg.veto_auc:
        reasons.append("diffuse")            # not a coherent state: no direction away from rest
    elif out["auc_clean"] < cfg.veto_auc:
        reasons.append("cleaning")
    if out["eye_sim"] > (cfg.eye_similarity if s.leak_power is None else cfg.eye_explained):
        reasons.append("eye")
    if out["hf_ratio"] > 1.0:
        reasons.append("spectrum")
    if out["cue_enrich"] > cfg.cue_enrichment:
        reasons.append("cue")
    out["veto"] = "+".join(reasons)
    return out


def peak_name(pattern: np.ndarray, eeg_names: list[str]) -> str:
    """Band and electrode where a band-power pattern is largest, e.g. 'beta@C3'."""
    n_ch = len(eeg_names)
    peak = int(np.abs(pattern).argmax())
    return f"{list(BANDS)[peak // n_ch]}@{eeg_names[peak % n_ch]}"


# ----------------------------------------------------------------------------
# one subject
# ----------------------------------------------------------------------------

def _tags(w: pd.DataFrame) -> np.ndarray:
    return np.where(w["label"] != "", w["label"], w["kind"])


def discover_subject(store: WindowStore, subject: str, cfg: DiscoveryConfig) -> tuple[pd.DataFrame, dict]:
    """(one row per state, one summary row) for a subject.

    summary["fates"] is scoring only: for each label, where its task windows
    of the first session ended up (see window_fates)."""
    first, later = sessions_of(store, subject)
    s1 = load_session(store, subject, first, recentre=cfg.recentre, rest_source=cfg.rest_source)
    model = fit_model(s1, cfg)
    r1 = model.apply(s1)
    a1, ep1 = r1.assign, episodes(s1, r1.assign)
    s2 = load_session(store, subject, later[0], recentre=cfg.recentre, rest_source=cfg.rest_source) if later else None
    r2 = ep2 = None
    if s2 is not None:
        r2 = model.apply(s2, refit_rest=True)
        ep2 = episodes(s2, r2.assign)

    use1 = s1.use
    states = sorted(c for c in model.states if ((a1 == c) & use1).any())
    ratio1 = rest_ratios(s1, r1.raw, model.k)
    ratio2 = rest_ratios(s2, r2.raw, model.k) if s2 is not None else None

    n_runs = s1.windows.loc[use1, "run"].nunique()
    tags, kinds = _tags(s1.windows), s1.windows["kind"].to_numpy()
    rows = []
    for c in states:
        member = (a1 == c) & use1
        e = ep1[ep1["cluster"] == c]
        row = dict(
            subject=subject, cluster=c, n=int(member.sum()), share=float(member.sum() / use1.sum()),
            rest_ratio=float(ratio1[c]), novelty=float(np.median(r1.d2[member]) / r1.cutoff),
            span_s=float(e["span_s"].median()), n_episodes=len(e),
            run_coverage=float(e["run"].nunique() / n_runs),
        )
        sustained = row["span_s"] >= cfg.min_run_s
        # Which of the "sustained" and "replicated" tests the state misses, by column name.
        misses = [] if sustained else ["span_s"]
        misses += [name for name, ok in (("n_episodes", row["n_episodes"] >= cfg.min_episodes),
                                         ("run_coverage", row["run_coverage"] >= cfg.min_run_coverage)) if not ok]
        if s2 is not None:
            m2 = (r2.assign == c) & s2.use
            e2 = ep2[ep2["cluster"] == c]
            row["s2_share_ratio"] = float(m2.sum() / s2.use.sum() / row["share"])
            row["s2_span_s"] = float(e2["span_s"].median()) if len(e2) else 0.0
            row["s2_rest_ratio"] = float(ratio2[c])
            lo, hi = cfg.occupancy_ratio
            if not lo <= row["s2_share_ratio"] <= hi:
                misses.append("s2_share_ratio")
            if row["s2_span_s"] < cfg.min_run_s:
                misses.append("s2_span_s")
            if model.mode == "cluster" and not row["s2_rest_ratio"] <= cfg.max_rest_ratio:
                misses.append("s2_rest_ratio")       # no longer rare during rest on the second day
        replicated = not [m for m in misses if m != "span_s"]
        row.update(veto_checks(s1, a1, r1.z, c, cfg))
        row.update(misses=" ".join(misses), sustained=sustained, replicated=replicated,
                   candidate=sustained and replicated and not row["veto"])
        # Scoring only: what the state turned out to hold.
        top = pd.Series(tags[member]).value_counts(normalize=True)
        row.update(top_tag=top.index[0], purity=float(top.iloc[0]),
                   top_kind=pd.Series(kinds[member]).value_counts().index[0])
        rows.append(row)
    clusters = pd.DataFrame(rows)

    # How well can task windows be told from rest windows at all in this embedding?
    # Uses timing (task vs rest), not classes. Near 0.5 means "novel against rest"
    # has nothing to work with for this subject.
    blocks, clear = s1.blocks(cfg.block_s)
    idx = np.flatnonzero((s1.task | (s1.rest & use1)) & clear)
    eye_task_rest = np.nan
    if s1.artifacts is not None and s1.eye_columns.any():
        # The same question put to the eye channels alone: do the eyes behave
        # differently in task and in rest?
        eye_task_rest = cv_auc(s1.artifacts[idx][:, s1.eye_columns], s1.task[idx].astype(int),
                               blocks[idx], cfg.seed)
    eye_run_peak = ""
    eye_run = (s1.windows["label"] == "eye_movements").to_numpy() & use1
    if eye_run.sum() >= 20:
        # Where the eye-movement run differs most from rest. On eye-cleaned data
        # this is what the cleaning left in that run: leftover eye activity if it
        # is frontal and slow, the brain doing something if it is not.
        eye_run_peak = peak_name(s1.bandpower[eye_run].mean(axis=0) - s1.bandpower[s1.rest & use1].mean(axis=0),
                                 s1.eeg_names)
    summary = dict(
        subject=subject, eye_cleaned=s1.eye_cleaned, eye_run_peak=eye_run_peak, k=model.k, n_states=len(states), n_candidates=0,
        auc_task_rest=cv_auc(r1.z[idx], s1.task[idx].astype(int), blocks[idx], cfg.seed),
        auc_task_rest_eye=eye_task_rest,
        state_share_task=float((a1[s1.task] != REST).mean()),
        state_share_rest=float((a1[s1.rest & use1] != REST).mean()),
        ari_s1=adjusted_rand_score(tags[s1.task], a1[s1.task]),
    )
    if s2 is not None:
        summary["ari_s2"] = adjusted_rand_score(_tags(s2.windows)[s2.task], r2.assign[s2.task])
    if model.mode == "cluster":
        summary["rest_ratios"] = " ".join(f"{v:.2f}" for v in np.sort(ratio1[~np.isnan(ratio1)]))
    if len(clusters):
        summary["n_candidates"] = int(clusters["candidate"].sum())
        art = clusters["top_kind"] == "artifact"
        task = clusters["top_kind"].isin(["imagery", "movement"])
        vetoed = clusters["veto"] != ""
        summary["artifact_vetoed"] = f"{int((art & vetoed).sum())}/{int(art.sum())}"
        summary["task_kept"] = f"{int((task & ~vetoed).sum())}/{int(task.sum())}"
        # Agreement when only candidate states count and everything else is "no state".
        keep = set(clusters.loc[clusters["candidate"], "cluster"])
        only = np.where(np.isin(a1, list(keep)), a1, REST)
        summary["ari_s1_candidates"] = adjusted_rand_score(tags[s1.task], only[s1.task])
    summary["fates"] = window_fates(subject, tags[s1.task], kinds[s1.task], a1[s1.task], clusters)
    return clusters, summary


def window_fates(subject: str, tags: np.ndarray, kinds: np.ndarray, assign: np.ndarray,
                 clusters: pd.DataFrame) -> list[dict]:
    """Per label, how many of its task windows ended up in a state that was kept
    (not vetoed), in a candidate, in a vetoed state, or in no state.

    This is the scoring that does not depend on which label a state is named
    after: a state can hold windows of several labels, and a label's windows
    can be spread over several states."""
    vetoed = set(clusters.loc[clusters["veto"] != "", "cluster"]) if len(clusters) else set()
    candidate = set(clusters.loc[clusters["candidate"], "cluster"]) if len(clusters) else set()
    states = set(clusters["cluster"]) if len(clusters) else set()
    in_state = np.isin(assign, list(states))
    in_vetoed = np.isin(assign, list(vetoed))
    in_candidate = np.isin(assign, list(candidate))
    rows = []
    for tag in sorted(set(tags)):
        mine = tags == tag
        rows.append(dict(subject=subject, label=tag, kind=pd.Series(kinds[mine]).value_counts().index[0],
                         n=int(mine.sum()), kept=int((mine & in_state & ~in_vetoed).sum()),
                         candidate=int((mine & in_candidate).sum()), vetoed=int((mine & in_vetoed).sum()),
                         no_state=int((mine & ~in_state).sum())))
    return rows


def trial_features(s: Session) -> tuple[np.ndarray, np.ndarray]:
    """Per trial, the worst window: (features, marked).

    Every window that lies mostly inside the trial counts, fixation and the
    seconds after the cue included, because a mark on a trial does not say where
    in the trial the artifact was. For each feature the largest value over those
    windows is kept; for the signed gaze features, the largest distance from the
    session's usual gaze.
    """
    w = s.windows
    inside = ((w["trial"] >= 0) & (w["kind"] != "break")).to_numpy()
    values = s.artifacts[inside].copy()
    for j, name in enumerate(s.artifact_names):
        if name.startswith("eog_mean_"):
            values[:, j] = np.abs(values[:, j] - np.median(values[:, j]))
    trials = w["trial"].to_numpy()[inside]
    worst = pd.DataFrame(values).groupby(trials).max()
    marked = pd.Series((w["flag"] > 0).to_numpy()[inside]).groupby(trials).max()
    return worst.to_numpy(), marked.to_numpy().astype(int)


def flagged_trials(store: WindowStore, subject: str, seed: int = 0) -> tuple[list[dict], list[tuple]]:
    """How well the artifact features find the trials the dataset itself marks as
    contaminated (the `flag` column): (one row per session, per-trial data for pooling).

    This scores the features against a judgement made independently of them:
    in BCI IV 2a an expert marked trials by eye; in the simulation the cued
    artifact trials are marked.

    Two ways of scoring, because a mark belongs to a whole trial:
      per window   only the windows inside the task period (auc, level, feature).
                   A marked trial whose artifact fell outside them counts
                   against the features unfairly.
      per trial    the worst window anywhere in the trial (auc_trial,
                   level_trial, feature_trial; see trial_features).
    The AUCs are cross-validated with whole trials held out. The levels are the
    one-sided score the veto uses (see artifact_level) and need no fitting, so
    they are given even for sessions with few marked trials.
    """
    first, later = sessions_of(store, subject)
    rows, pooled = [], []
    for session in [first] + list(later):
        s = load_session(store, subject, session)
        if s.artifacts is None:
            continue
        w, names = s.windows, list(s.artifact_names)
        flagged = (w["flag"] > 0).to_numpy()
        trials = w["trial"].to_numpy()
        idx = np.flatnonzero(s.task)
        y, eye = flagged[idx].astype(int), s.eye_columns
        worst, marked = trial_features(s)
        row = dict(subject=subject, session=session, n_trials=int(len(marked)), flagged_trials=int(marked.sum()),
                   auc=cv_auc(s.artifacts[idx], y, trials[idx], seed), level=np.nan, feature="",
                   auc_trial=cv_auc(worst, marked, np.arange(len(marked)), seed, min_class=10),
                   level_trial=np.nan, feature_trial="", auc_trial_eye=np.nan, auc_trial_other=np.nan)
        row["level"], row["feature"] = artifact_level(s.artifacts, names, s.task & flagged, s.task & ~flagged)
        row["level_trial"], row["feature_trial"] = artifact_level(worst, [n.replace("eog_mean_", "eog_gaze_")
                                                                          for n in names],
                                                                  marked == 1, marked == 0, min_n=5)
        if eye.any():
            row["auc_trial_eye"] = cv_auc(worst[:, eye], marked, np.arange(len(marked)), seed, min_class=10)
            row["auc_trial_other"] = cv_auc(worst[:, ~eye], marked, np.arange(len(marked)), seed, min_class=10)
        rows.append(row)
        # Put sessions on one scale before pooling: amplitudes differ between days.
        centre = np.median(worst, axis=0)
        spread = np.subtract(*np.percentile(worst, [75, 25], axis=0)) + 1e-9
        pooled.append(((worst - centre) / spread, marked, f"{subject}-{session}"))
    return rows, pooled


def run_flagged_trials(out_dir: str, dataset: str, role: str = "train", subjects: list[str] | None = None,
                       results_dir: str = "results/artifact_check", seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """(per-session table, pooled result). The pooled AUC is per trial, over all
    sessions together, each session scored by a classifier fitted on the others."""
    store = WindowStore(out_dir, dataset)
    explicit = bool(subjects)
    subjects = subjects or subjects_with_role(store, role)
    if not subjects:
        raise ValueError(f"no '{role}' subjects in {dataset}; has prep been run?")
    rows, parts = [], []
    for subject in subjects:
        r, p = flagged_trials(store, subject, seed)
        rows += r
        parts += p
    table = pd.DataFrame(rows)
    pooled = dict(n_sessions=len(parts), n_trials=0, flagged_trials=0, auc_trial=float("nan"))
    if parts:
        x = np.vstack([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        groups = np.concatenate([[i] * len(p[1]) for i, p in enumerate(parts)])
        pooled.update(n_trials=int(len(y)), flagged_trials=int(y.sum()))
        if len(parts) >= 2:
            pooled["auc_trial"] = cv_auc(x, y, groups, seed, cap=len(y))
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(path / f"{dataset}_{'subset' if explicit else role}.csv", index=False)
    return table, pooled


def run_discovery(out_dir: str, dataset: str, role: str = "train", subjects: list[str] | None = None,
                  results_dir: str = "results/discovery",
                  cfg: DiscoveryConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(states, per-subject summary, where each label's windows ended up)."""
    cfg = cfg or DiscoveryConfig()
    store = WindowStore(out_dir, dataset)
    explicit = bool(subjects)
    subjects = subjects or subjects_with_role(store, role)
    if not subjects:
        raise ValueError(f"no '{role}' subjects in {dataset}; has prep been run?")
    all_clusters, summaries, fates = [], [], []
    for subject in subjects:
        clusters, summary = discover_subject(store, subject, cfg)
        fates += summary.pop("fates")
        all_clusters.append(clusters)
        summaries.append(summary)
        log.info("%s sub-%s: %d clusters, %d states, %d candidates, ARI %.3f", dataset, subject,
                 summary["k"], summary["n_states"], summary["n_candidates"], summary["ari_s1"])
    clusters = pd.concat(all_clusters, ignore_index=True)
    summary = pd.DataFrame(summaries)

    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset}_{'subset' if explicit else role}"
    clusters.to_csv(path / f"{tag}_clusters.csv", index=False)
    summary.to_csv(path / f"{tag}_summary.csv", index=False)
    fates = pd.DataFrame(fates)
    fates.to_csv(path / f"{tag}_fates.csv", index=False)
    (path / f"{tag}_config.json").write_text(json.dumps(vars(cfg), indent=1, default=list))
    log.info("wrote %s", path / f"{tag}_clusters.csv")
    return clusters, summary, fates
