"""Phase 4: discover candidate control states, on hand-made features.

Per subject, everything is fitted on the first session and applied frozen to
the second:

  1. Embed every window: covariance -> tangent space (recentred on that
     session's own rest) -> standardize -> PCA.
  2. Leave out windows touching the first second after a cue.
  3. Rest model: a Gaussian (Ledoit-Wolf covariance) on rest embeddings. A
     window is novel when its Mahalanobis distance exceeds a percentile of
     held-back rest windows.
  4. Cluster the novel windows with k-means (k by silhouette unless given).
  5. Score each cluster:
       novel       by construction; reported as distance relative to the cut-off
       sustained   it comes in unbroken stretches (median stretch >= min_run_s)
       replicated  many separate stretches, spread over the recording's runs,
                   and in session 2 it is still there and still sustained
  6. Artifact veto, five checks (see veto_checks).

A cluster that is sustained, replicated and not vetoed is a candidate control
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
    n_components: int = 20
    novelty_percentile: float = 95.0
    k: int | None = None                 # None: pick by silhouette within k_range
    k_range: tuple[int, int] = (2, 8)
    min_run_s: float = 3.0               # a 2 s window alone is not "sustained"
    min_episodes: int = 10
    min_run_coverage: float = 0.5
    occupancy_ratio: tuple[float, float] = (0.5, 2.0)
    veto_auc: float = 0.7
    eye_similarity: float = 0.7
    cue_enrichment: float = 2.0
    seed: int = 0


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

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

    @property
    def use(self) -> np.ndarray:
        return ~self.windows["post_cue"].to_numpy()

    @property
    def rest(self) -> np.ndarray:
        w = self.windows
        return (w["task_free"] & (w["label"] != "eyes_closed")).to_numpy()

    @property
    def task(self) -> np.ndarray:
        w = self.windows
        return ((w["trial"] >= 0) & w["pure"] & ~w["post_cue"] & w["kind"].isin(TASK_KINDS)).to_numpy()


def load_session(store: WindowStore, subject: str, session: str, chunk: int = 1000) -> Session:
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
    tangent, _ = tangent_space(cov, reference=cov[rest].mean(axis=0))

    art = high = None
    if meta["wide_channels"]:
        wide = sel.select(copy="wide")
        parts = [artifact_features(wide.batch(range(i, min(i + chunk, len(wide)))), wide.sfreq(),
                                   meta["eeg_names"], meta["eog_names"], meta["ch_pos_m"])
                 for i in range(0, len(wide), chunk)]
        art = np.concatenate([p[0] for p in parts])
        high = np.concatenate([p[2] for p in parts])
    return Session(session, w, tangent, np.concatenate(bp), art, high, meta["eeg_names"],
                   float(meta["window"]["step_s"]), float(meta["window"]["length_s"]))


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


@dataclass
class Model:
    embed: object
    rest: LedoitWolf
    cutoff: float
    kmeans: KMeans | None
    percentile: float

    @property
    def k(self) -> int:
        return 0 if self.kmeans is None else self.kmeans.n_clusters

    def apply(self, s: Session, refit_rest: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """(cluster per window with REST for not-novel, embedding, squared distance
        from rest, cut-off).

        refit_rest: fit the rest model on this session's own rest windows, as a
        new day's calibration would. The embedding and the clusters stay frozen.
        """
        z = self.embed.transform(s.tangent)
        rest, cutoff = fit_rest(z, s, self.percentile) if refit_rest else (self.rest, self.cutoff)
        d2 = rest.mahalanobis(z)
        assign = np.full(len(z), REST)
        if self.kmeans is not None:
            novel = d2 > cutoff
            assign[novel] = self.kmeans.predict(z[novel])
        return assign, z, d2, cutoff


def fit_model(s: Session, cfg: DiscoveryConfig) -> Model:
    use = s.use
    n_comp = min(cfg.n_components, s.tangent.shape[1], int(use.sum()) - 1)
    embed = make_pipeline(StandardScaler(), PCA(n_comp, random_state=cfg.seed)).fit(s.tangent[use])
    z = embed.transform(s.tangent)

    rest, cutoff = fit_rest(z, s, cfg.novelty_percentile)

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
    return Model(embed, rest, cutoff, kmeans, cfg.novelty_percentile)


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

def cv_auc(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int, cap: int = 2000) -> float:
    """Cross-validated AUC of a linear classifier, with whole recording runs held
    out together (windows of one run overlap). NaN when a class is too small."""
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:cap] for c in (0, 1)])
    x, y, groups = x[keep], y[keep], groups[keep]
    if min((y == 0).sum(), (y == 1).sum()) < 20:
        return float("nan")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    both = [g for g in np.unique(groups) if len(np.unique(y[groups == g])) == 2]
    try:
        if len(both) < 2:
            raise ValueError("too few runs holding both classes")
        cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
        p = cross_val_predict(clf, x, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    except ValueError:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        p = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def veto_checks(s: Session, assign: np.ndarray, z: np.ndarray, cluster: int, cfg: DiscoveryConfig,
                artifact_clusters: frozenset[int] = frozenset()) -> dict:
    """The five checks for one cluster. A check that cannot be computed is NaN
    and does not veto.

    1 decodable   artifact features alone separate the cluster from rest, or from
                  the other clusters (auc_art_rest, auc_art_others > veto_auc).
                  `artifact_clusters` are left out of "the other clusters": a clean
                  state is trivially told apart from a jaw clench by its lack of
                  muscle activity, and that must not count against it.
    2 cleaning    the cluster separates from rest in the embedding (auc_emb), but no
                  longer does once everything the artifact features can linearly
                  explain is removed from it (auc_clean < veto_auc). Stands in for
                  ICA cleaning. A cluster that never separated is marked "diffuse":
                  windows that are unusual without being unusual in the same way.
    3 eye         its band-power pattern against rest looks like the eye-movement
                  run's (eye_sim > eye_similarity)
    4 spectrum    its largest difference from rest is above 30 Hz, not in 4-30 Hz
                  (hf_ratio > 1)
    5 cue lock    it lives in the windows right after cues (cue_enrich > cue_enrichment)
    """
    use, rest = s.use, s.rest & s.use
    member = (assign == cluster) & use
    others = (assign != cluster) & (assign != REST) & ~np.isin(assign, list(artifact_clusters)) & use
    runs = s.windows["run"].to_numpy()
    out = dict(auc_art_rest=np.nan, auc_art_others=np.nan, auc_emb=np.nan, auc_clean=np.nan,
               eye_sim=np.nan, hf_ratio=np.nan, cue_enrich=np.nan)

    def auc(features, a, b):
        idx = np.flatnonzero(a | b)
        return cv_auc(features[idx], a[idx].astype(int), runs[idx], cfg.seed)

    out["auc_emb"] = auc(z, member, rest)
    if s.artifacts is not None:
        out["auc_art_rest"] = auc(s.artifacts, member, rest)
        out["auc_art_others"] = auc(s.artifacts, member, others)
        art = StandardScaler().fit_transform(s.artifacts[use])
        residual = np.zeros_like(z)
        residual[use] = z[use] - Ridge(alpha=1.0).fit(art, z[use]).predict(art)
        out["auc_clean"] = auc(residual, member, rest)

    n_ch = len(s.eeg_names)
    pattern = s.bandpower[member].mean(axis=0) - s.bandpower[rest].mean(axis=0)
    eyes = (s.windows["label"] == "eye_movements").to_numpy() & use
    if eyes.sum() >= 20:
        template = s.bandpower[eyes].mean(axis=0) - s.bandpower[rest].mean(axis=0)
        out["eye_sim"] = float(pattern @ template / (np.linalg.norm(pattern) * np.linalg.norm(template) + 1e-12))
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

    peak = int(np.abs(pattern).argmax())
    out["peak"] = f"{list(BANDS)[peak // n_ch]}@{s.eeg_names[peak % n_ch]}"
    reasons = []
    if max(np.nan_to_num([out["auc_art_rest"], out["auc_art_others"]])) > cfg.veto_auc:
        reasons.append("decodable")
    if out["auc_emb"] < cfg.veto_auc:
        reasons.append("diffuse")            # not a coherent state: no direction away from rest
    elif out["auc_clean"] < cfg.veto_auc:
        reasons.append("cleaning")
    if out["eye_sim"] > cfg.eye_similarity:
        reasons.append("eye")
    if out["hf_ratio"] > 1.0:
        reasons.append("spectrum")
    if out["cue_enrich"] > cfg.cue_enrichment:
        reasons.append("cue")
    out["veto"] = "+".join(reasons)
    return out


# ----------------------------------------------------------------------------
# one subject
# ----------------------------------------------------------------------------

def _tags(w: pd.DataFrame) -> np.ndarray:
    return np.where(w["label"] != "", w["label"], w["kind"])


def discover_subject(store: WindowStore, subject: str, cfg: DiscoveryConfig) -> tuple[pd.DataFrame, dict]:
    """(one row per cluster, one summary row) for a subject."""
    first, later = sessions_of(store, subject)
    s1 = load_session(store, subject, first)
    model = fit_model(s1, cfg)
    a1, z1, d1, _ = model.apply(s1)
    ep1 = episodes(s1, a1)
    s2 = load_session(store, subject, later[0]) if later else None
    a2 = ep2 = None
    if s2 is not None:
        a2, _, _, _ = model.apply(s2, refit_rest=True)
        ep2 = episodes(s2, a2)

    # First pass of the veto: which clusters do the artifact features pick out from rest?
    first_pass = {c: veto_checks(s1, a1, z1, c, cfg) for c in range(model.k) if ((a1 == c) & s1.use).any()}
    artifact_clusters = frozenset(c for c, v in first_pass.items() if v["auc_art_rest"] > cfg.veto_auc)

    use1 = s1.use
    n_runs = s1.windows.loc[use1, "run"].nunique()
    tags, kinds = _tags(s1.windows), s1.windows["kind"].to_numpy()
    rows = []
    for c in range(model.k):
        member = (a1 == c) & use1
        if not member.any():
            continue
        e = ep1[ep1["cluster"] == c]
        row = dict(
            subject=subject, cluster=c, n=int(member.sum()), share=float(member.sum() / use1.sum()),
            novelty=float(np.median(d1[member]) / model.cutoff),
            span_s=float(e["span_s"].median()), n_episodes=len(e),
            run_coverage=float(e["run"].nunique() / n_runs),
        )
        sustained = row["span_s"] >= cfg.min_run_s
        replicated = row["n_episodes"] >= cfg.min_episodes and row["run_coverage"] >= cfg.min_run_coverage
        if s2 is not None:
            m2 = (a2 == c) & s2.use
            e2 = ep2[ep2["cluster"] == c]
            row["s2_share_ratio"] = float(m2.sum() / s2.use.sum() / row["share"])
            row["s2_span_s"] = float(e2["span_s"].median()) if len(e2) else 0.0
            lo, hi = cfg.occupancy_ratio
            replicated = replicated and lo <= row["s2_share_ratio"] <= hi and row["s2_span_s"] >= cfg.min_run_s
        row.update(first_pass[c] if c in artifact_clusters
                   else veto_checks(s1, a1, z1, c, cfg, artifact_clusters))
        row.update(sustained=sustained, replicated=replicated,
                   candidate=sustained and replicated and not row["veto"])
        # Scoring only: what the cluster turned out to hold.
        top = pd.Series(tags[member]).value_counts(normalize=True)
        row.update(top_tag=top.index[0], purity=float(top.iloc[0]),
                   top_kind=pd.Series(kinds[member]).value_counts().index[0])
        rows.append(row)
    clusters = pd.DataFrame(rows)

    summary = dict(subject=subject, k=model.k, novel_share=float(((a1 != REST) & use1).mean() / use1.mean()),
                   novel_share_task=float((a1[s1.task] != REST).mean()), n_candidates=0,
                   ari_s1=adjusted_rand_score(tags[s1.task], a1[s1.task]))
    if s2 is not None:
        summary["ari_s2"] = adjusted_rand_score(_tags(s2.windows)[s2.task], a2[s2.task])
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
    return clusters, summary


def run_discovery(out_dir: str, dataset: str, role: str = "train", subjects: list[str] | None = None,
                  results_dir: str = "results/discovery",
                  cfg: DiscoveryConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or DiscoveryConfig()
    store = WindowStore(out_dir, dataset)
    explicit = bool(subjects)
    subjects = subjects or subjects_with_role(store, role)
    if not subjects:
        raise ValueError(f"no '{role}' subjects in {dataset}; has prep been run?")
    all_clusters, summaries = [], []
    for subject in subjects:
        clusters, summary = discover_subject(store, subject, cfg)
        all_clusters.append(clusters)
        summaries.append(summary)
        log.info("%s sub-%s: %d clusters, %d candidates, ARI %.3f", dataset, subject,
                 summary["k"], summary["n_candidates"], summary["ari_s1"])
    clusters = pd.concat(all_clusters, ignore_index=True)
    summary = pd.DataFrame(summaries)

    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset}_{'subset' if explicit else role}"
    clusters.to_csv(path / f"{tag}_clusters.csv", index=False)
    summary.to_csv(path / f"{tag}_summary.csv", index=False)
    (path / f"{tag}_config.json").write_text(json.dumps(vars(cfg), indent=1))
    log.info("wrote %s", path / f"{tag}_clusters.csv")
    return clusters, summary
