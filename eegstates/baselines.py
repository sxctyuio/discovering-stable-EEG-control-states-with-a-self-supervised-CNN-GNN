"""Phase 1 baselines.

Both work per subject, fit on the first session and score on the second, and
use the same windows discovery will use: cued task windows that lie inside
one segment and clear the first second after the cue. Cue timing selects the
windows; class labels are only ever used to score.

kmeans   Unsupervised. Hand-made features -> standardize -> PCA -> k-means
         with one cluster per class. Scored against the hidden labels. This
         is the number discovery has to beat at Gate B.
eegnet   Supervised. Checks that the pipeline (filtering, windows, labels,
         cue alignment) carries class information at all. Not a competitor.

By default only the `train` subjects are scored, so the held-out subjects
stay unseen until the method is frozen. Pass role="test" for the Gate B
reference numbers.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import window_features
from .splits import FIRST_SESSION
from .store import WindowStore

log = logging.getLogger(__name__)

TASK_QUERY = ("subject == '{subject}' and session == '{session}' and trial >= 0 "
              "and pure and not post_cue and kind in ['imagery', 'movement', 'artifact']")


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

def subjects_with_role(store: WindowStore, role: str) -> list[str]:
    roles = json.loads((store.dir / "splits.json").read_text())
    present = set(store.windows["subject"])
    return sorted(s for s, r in roles.items() if s in present and (role == "all" or r == role))


def sessions_of(store: WindowStore, subject: str) -> tuple[str, list[str]]:
    """(fit session, the sessions to score on)."""
    sessions = sorted(store.windows.loc[store.windows["subject"] == subject, "session"].unique())
    first = FIRST_SESSION.get(store.dataset, sessions[0])
    if first not in sessions:
        first = sessions[0]
    return first, [s for s in sessions if s != first]


def task_windows(store: WindowStore, subject: str, session: str):
    """(x, labels, trial numbers, sampling rate) for one subject and session."""
    sel = store.select(TASK_QUERY.format(subject=subject, session=session))
    if len(sel) == 0:
        raise ValueError(f"no task windows for subject {subject} session {session}")
    x = sel.batch(range(len(sel)))
    return x, sel.windows["label"].to_numpy(), sel.windows["trial"].to_numpy(), sel.sfreq()


# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------

def best_map(clusters: np.ndarray, classes: np.ndarray, k: int) -> np.ndarray:
    """cluster -> class assignment that maximizes agreement (Hungarian method)."""
    table = np.zeros((k, k), dtype=int)
    np.add.at(table, (clusters, classes), 1)
    rows, cols = linear_sum_assignment(-table)
    mapping = np.zeros(k, dtype=int)
    mapping[rows] = cols
    return mapping


def mapped_accuracy(clusters: np.ndarray, classes: np.ndarray, k: int) -> float:
    return float((best_map(clusters, classes, k)[clusters] == classes).mean())


def chance_accuracy(clusters: np.ndarray, classes: np.ndarray, k: int, rng, n: int = 50) -> float:
    """What best-map accuracy looks like when the labels carry no information.

    It sits above 1/k because the mapping is chosen after seeing the labels.
    """
    return float(np.mean([mapped_accuracy(clusters, rng.permutation(classes), k) for _ in range(n)]))


# ----------------------------------------------------------------------------
# unsupervised: features + k-means
# ----------------------------------------------------------------------------

def kmeans_subject(store: WindowStore, subject: str, features: str = "bandpower",
                   seed: int = 0, n_components: int = 20) -> dict:
    fit_session, test_sessions = sessions_of(store, subject)
    x, labels, _, sfreq = task_windows(store, subject, fit_session)
    names = sorted(set(labels))
    k = len(names)
    y = np.array([names.index(lab) for lab in labels])
    f = window_features(x, sfreq, features)

    n_comp = min(n_components, f.shape[1], f.shape[0] - 1)
    model = make_pipeline(StandardScaler(), PCA(n_comp, random_state=seed),
                          KMeans(k, n_init=10, random_state=seed))
    clusters = model.fit_predict(f)
    mapping = best_map(clusters, y, k)
    rng = np.random.default_rng(seed)
    row = dict(
        subject=subject, features=features, k=k, n_fit=len(y),
        fit_ari=adjusted_rand_score(y, clusters),
        fit_nmi=normalized_mutual_info_score(y, clusters),
        fit_acc=float((mapping[clusters] == y).mean()),
        chance_acc=chance_accuracy(clusters, y, k, rng),
    )
    for session in test_sessions[:1]:
        xt, labels_t, _, _ = task_windows(store, subject, session)
        keep = np.isin(labels_t, names)
        yt = np.array([names.index(lab) for lab in labels_t[keep]])
        # Features are recomputed on the new session alone (the covariance
        # reference is that session's own mean); the scaler, PCA, centroids and
        # the cluster -> class map all come from the first session.
        ct = model.predict(window_features(xt[keep], sfreq, features))
        row.update(
            n_test=len(yt),
            test_ari=adjusted_rand_score(yt, ct),
            test_nmi=normalized_mutual_info_score(yt, ct),
            test_acc=float((mapping[ct] == yt).mean()),   # fixed map: does the state replicate?
        )
    return row


# ----------------------------------------------------------------------------
# supervised: EEGNet
# ----------------------------------------------------------------------------

def _split_trials(y: np.ndarray, trials: np.ndarray, fraction: float, rng) -> np.ndarray:
    """Boolean mask of validation windows. Whole trials are held out, per class,
    because the windows of one trial overlap."""
    val = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        ids = rng.permutation(np.unique(trials[y == c]))
        n = max(1, int(round(fraction * len(ids))))
        val |= np.isin(trials, ids[:n])
    return val


def eegnet_subject(store: WindowStore, subject: str, epochs: int = 150, seed: int = 0,
                   device: str = "auto", batch_size: int = 64, lr: float = 1e-3) -> dict:
    import torch
    from torch import nn

    from .eegnet import EEGNet, pick_device

    fit_session, test_sessions = sessions_of(store, subject)
    x, labels, trials, sfreq = task_windows(store, subject, fit_session)
    names = sorted(set(labels))
    y = np.array([names.index(lab) for lab in labels])
    rng = np.random.default_rng(seed)
    val = _split_trials(y, trials, 0.2, rng)

    torch.manual_seed(seed)
    dev = pick_device(device)
    net = EEGNet(x.shape[1], x.shape[2], len(names), sfreq).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xt = torch.from_numpy(x).to(dev)
    yt = torch.from_numpy(y).to(dev)
    train_idx = np.flatnonzero(~val)
    val_idx = torch.from_numpy(np.flatnonzero(val)).to(dev)

    def accuracy(xs, ys) -> float:
        net.eval()
        with torch.no_grad():
            return float((net(xs).argmax(1) == ys).float().mean())

    best_acc, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(train_idx)
        for i in range(0, len(order), batch_size):
            idx = torch.from_numpy(order[i: i + batch_size]).to(dev)
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss_fn(net(xt[idx]), yt[idx]).backward()
            opt.step()
            net.clip_weights()
        acc = accuracy(xt[val_idx], yt[val_idx])
        if acc > best_acc:     # keep the first epoch that reaches the best validation score
            best_acc, best_epoch = acc, epoch
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)

    row = dict(subject=subject, k=len(names), n_train=int((~val).sum()), n_val=int(val.sum()),
               best_epoch=best_epoch, val_acc=best_acc, chance_acc=1.0 / len(names))
    for session in test_sessions[:1]:
        xs, labels_s, trials_s, _ = task_windows(store, subject, session)
        keep = np.isin(labels_s, names)
        ys = np.array([names.index(lab) for lab in labels_s[keep]])
        net.eval()
        with torch.no_grad():
            scores = net(torch.from_numpy(xs[keep]).to(dev)).cpu().numpy()
        per_trial = pd.DataFrame(scores).groupby(trials_s[keep]).mean()
        trial_class = pd.Series(ys).groupby(trials_s[keep]).first()
        row.update(
            n_test=len(ys),
            test_acc=float((scores.argmax(1) == ys).mean()),
            # A trial's windows averaged: closer to how trial-based papers report.
            test_trial_acc=float((per_trial.to_numpy().argmax(1) == trial_class.to_numpy()).mean()),
        )
    return row


# ----------------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------------

def run_baseline(out_dir: str, dataset: str, method: str, role: str = "train",
                 subjects: list[str] | None = None, results_dir: str = "results/baselines",
                 **options) -> pd.DataFrame:
    store = WindowStore(out_dir, dataset)
    explicit = bool(subjects)
    subjects = subjects or subjects_with_role(store, role)
    if not subjects:
        raise ValueError(f"no '{role}' subjects in {dataset}; has prep been run?")
    fn = {"kmeans": kmeans_subject, "eegnet": eegnet_subject}[method]
    rows = []
    for subject in subjects:
        row = fn(store, subject, **options)
        rows.append(row)
        shown = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}
        log.info("%s %s %s", dataset, method, shown)
    table = pd.DataFrame(rows)
    mean = table.mean(numeric_only=True).to_dict()
    mean.update(subject="mean")
    table = pd.concat([table, pd.DataFrame([mean])], ignore_index=True)

    scope = "subset" if explicit else role
    tag = f"{dataset}_{method}" + (f"_{options['features']}" if method == "kmeans" else "") + f"_{scope}"
    path = Path(results_dir) / f"{tag}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    log.info("wrote %s", path)
    return table
