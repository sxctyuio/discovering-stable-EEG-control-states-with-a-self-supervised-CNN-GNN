"""Where does discovery lose the class information?

The k-means baseline and discovery start from the same covariance features,
yet the baseline's clusters agree with the hidden classes far better. The two
differ in six ways. This walks from one to the other a step at a time and
scores every step the same way, so the step that costs the agreement shows.

  1 baseline            scaler and PCA fitted on the task windows, k-means with
                        as many clusters as there are classes, fitted on the
                        task windows
  2 PCA on all windows  the embedding is fitted on every window, as discovery's is
  3 rest whitening      distances are measured relative to how rest varies
  4 fit on non-rest     the clusters are fitted on every window that is not rest
                        (post-cue and mixed windows and calibration runs included)
  5 fit on all windows  ... and on the rest windows too
  6 12 clusters         discovery's cluster count: these are discovery's clusters
  7 states only         only clusters that are rare in rest count; the others
                        become "no state". This is what discovery reports.

Scoring is on the pure task windows, against the class labels: agreement on the
first session (the one fitted on) and on the second (the embedding and clusters
frozen, the rest model refitted, as discovery does). `ami` is adjusted mutual
information, which is less sensitive than ARI to there being more clusters
than classes: compare steps 5 and 6 on it.

"baseline, 12 clusters" is step 1 with 12 clusters, to show what the cluster
count alone does to the scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .baselines import sessions_of
from .discovery import DiscoveryConfig, _tags, fit_model, fit_rest, load_session, whiten
from .store import WindowStore

STEPS = ["1 baseline", "baseline, 12 clusters", "2 PCA on all windows", "3 rest whitening",
         "4 fit on non-rest", "5 fit on all windows", "6 12 clusters", "7 states only"]


def ladder_subject(store: WindowStore, subject: str, cfg: DiscoveryConfig | None = None) -> list[dict]:
    cfg = cfg or DiscoveryConfig()
    first, later = sessions_of(store, subject)
    s1 = load_session(store, subject, first)
    s2 = load_session(store, subject, later[0]) if later else None
    y1 = _tags(s1.windows)[s1.task]
    y2 = _tags(s2.windows)[s2.task] if s2 is not None else None
    k_true = len(set(y1))
    k_all = cfg.k or cfg.k_all
    rows = []

    def score(step, c1, c2):
        row = dict(subject=subject, step=step, ari_s1=adjusted_rand_score(y1, c1),
                   ami_s1=adjusted_mutual_info_score(y1, c1))
        if c2 is not None:
            row.update(ari_s2=adjusted_rand_score(y2, c2), ami_s2=adjusted_mutual_info_score(y2, c2))
        rows.append(row)

    def kmeans(x, k):
        return KMeans(k, n_init=10, random_state=cfg.seed).fit(x)

    # 1: everything fitted on the task windows
    n_comp = min(cfg.n_components, s1.tangent.shape[1], int(s1.task.sum()) - 1)
    own = make_pipeline(StandardScaler(), PCA(n_comp, random_state=cfg.seed)).fit(s1.tangent[s1.task])
    t1 = own.transform(s1.tangent[s1.task])
    t2 = own.transform(s2.tangent[s2.task]) if s2 is not None else None
    for step, k in (("1 baseline", k_true), ("baseline, 12 clusters", k_all)):
        km = kmeans(t1, k)
        score(step, km.labels_, km.predict(t2) if t2 is not None else None)

    # 2-7: discovery's embedding
    model = fit_model(s1, cfg)
    z1 = model.embed.transform(s1.tangent)
    u1 = whiten(z1, model.rest)
    z2 = u2 = None
    if s2 is not None:
        z2 = model.embed.transform(s2.tangent)
        u2 = whiten(z2, fit_rest(z2, s2, model.percentile)[0])

    def step(name, space1, space2, fit_on, k):
        km = kmeans(space1[fit_on], k)
        score(name, km.predict(space1[s1.task]), km.predict(space2[s2.task]) if space2 is not None else None)

    non_rest = s1.use & ~s1.rest
    step("2 PCA on all windows", z1, z2, s1.task, k_true)
    step("3 rest whitening", u1, u2, s1.task, k_true)
    step("4 fit on non-rest", u1, u2, non_rest, k_true)
    step("5 fit on all windows", u1, u2, s1.use, k_true)

    r1 = model.apply(s1)
    r2 = model.apply(s2, refit_rest=True) if s2 is not None else None
    score("6 12 clusters", r1.raw[s1.task], r2.raw[s2.task] if r2 is not None else None)
    score("7 states only", r1.assign[s1.task], r2.assign[s2.task] if r2 is not None else None)
    return rows


def run_ladder(out_dir: str, dataset: str, role: str = "train", subjects: list[str] | None = None,
               results_dir: str = "results/parity", cfg: DiscoveryConfig | None = None) -> pd.DataFrame:
    from pathlib import Path

    from .baselines import subjects_with_role

    store = WindowStore(out_dir, dataset)
    explicit = bool(subjects)
    subjects = subjects or subjects_with_role(store, role)
    if not subjects:
        raise ValueError(f"no '{role}' subjects in {dataset}; has prep been run?")
    table = pd.DataFrame([row for subject in subjects for row in ladder_subject(store, subject, cfg)])
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(path / f"{dataset}_{'subset' if explicit else role}.csv", index=False)
    return table
