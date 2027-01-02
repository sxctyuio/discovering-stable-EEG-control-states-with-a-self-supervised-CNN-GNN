"""Command line.

    python -m eegstates prep --dataset sim
    python -m eegstates prep --dataset bnci2a --subjects 1 2
    python -m eegstates prep --dataset eegmmi --config configs/phase1.yaml
    python -m eegstates summary --dataset bnci2a
    python -m eegstates baseline --dataset bnci2a --method kmeans --features riemann
    python -m eegstates baseline --dataset bnci2a --method eegnet
    python -m eegstates discover --dataset bnci2a
    python -m eegstates prep --dataset bnci2a --eog-regression --out-dir data/processed_clean
    python -m eegstates artifact-check --dataset bnci2a
    python -m eegstates parity --dataset bnci2a --out-dir data/processed_clean
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, load_config
from .loaders import bnci2a, eegmmi, sim
from .preprocess import preprocess_session
from .splits import split_of, subject_roles
from .store import read_windows

log = logging.getLogger("eegstates")
LOADERS = {"bnci2a": bnci2a, "eegmmi": eegmmi, "sim": sim}


def all_subjects(dataset: str, cfg: Config) -> list[int]:
    ds = cfg.datasets[dataset]
    if ds.subjects is not None:
        universe = list(ds.subjects)
    elif dataset == "sim":
        universe = sim.all_subjects(cfg)
    else:
        universe = list(LOADERS[dataset].ALL_SUBJECTS)
    return [s for s in universe if s not in ds.exclude_subjects]


def finalize(dataset: str, cfg: Config) -> pd.DataFrame:
    """Gather every processed session into windows.csv and assign splits."""
    root = Path(cfg.out_dir) / dataset
    parts = [read_windows(p) for p in sorted(root.glob("sub-*/ses-*/windows.csv"))]
    if not parts:
        raise FileNotFoundError(f"no processed sessions under {root}")
    windows = pd.concat(parts, ignore_index=True)
    roles = subject_roles(dataset, all_subjects(dataset, cfg), cfg)
    windows["split"] = [
        split_of(dataset, roles.get(sub, "train"), ses)
        for sub, ses in zip(windows["subject"], windows["session"])
    ]
    windows.to_csv(root / "windows.csv", index=False)
    (root / "splits.json").write_text(json.dumps(roles, indent=1))
    (root / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    if dataset == "sim":
        (root / "ground_truth.json").write_text(json.dumps(sim.ground_truth(cfg), indent=1))
    return windows


def prep(dataset: str, cfg: Config, subjects: list[int] | None = None) -> int:
    previous = Path(cfg.out_dir) / dataset / "config.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        was = (bool(old.get("eog_regression", False)), bool(old.get("plant", {}).get("enabled", False)))
        now = (cfg.eog_regression, cfg.plant.enabled)
        if was != now:
            def state(pair):
                return (("with" if pair[0] else "without") + " eye removal, "
                        + ("with" if pair[1] else "without") + " planted states")
            print(f"{previous.parent} was prepared {state(was)}; this run is {state(now)}.\n"
                  f"Keep the two apart: give this one its own folder with --out-dir.")
            return 1
    subjects = subjects or all_subjects(dataset, cfg)
    failed = []
    for subject in subjects:
        try:
            for session, recordings in LOADERS[dataset].iter_sessions(subject, cfg):
                t0 = time.time()
                if cfg.plant.enabled:
                    from .plant import plant_session
                    counts = plant_session(recordings, cfg)
                    log.info("%s sub-%03d ses-%s planted: %s", dataset, subject, session,
                             ", ".join(f"{n} trials {name}" for name, n in counts.items()))
                windows = preprocess_session(recordings, cfg)
                minutes = sum(r.duration_s for r in recordings) / 60
                log.info("%s sub-%03d ses-%s: %d runs, %.1f min, %d windows (%.1f s)",
                         dataset, subject, session, len(recordings), minutes, len(windows),
                         time.time() - t0)
        except Exception as err:  # keep going: one bad download should not stop 108 others
            log.error("%s sub-%03d failed: %s: %s", dataset, subject, type(err).__name__, err)
            failed.append(subject)
    if len(failed) < len(subjects):
        windows = finalize(dataset, cfg)
        log.info("wrote %s (%d windows)", Path(cfg.out_dir) / dataset / "windows.csv", len(windows))
    if failed:
        log.error("failed subjects: %s", failed)
    return 1 if failed else 0


def summary(dataset: str, cfg: Config) -> int:
    path = Path(cfg.out_dir) / dataset / "windows.csv"
    if not path.exists():
        print(f"No processed data for '{dataset}' at {path}.\n"
              f"Run this first:  python -m eegstates prep --dataset {dataset}")
        return 1
    w = read_windows(path)
    print(f"{dataset}: {len(w)} windows, {w['subject'].nunique()} subjects")
    print("\nsubjects per split")
    print(w.groupby("split")["subject"].nunique().to_string())
    print("\nwindows by split and kind")
    print(pd.crosstab(w["split"], w["kind"]).to_string())
    usable = w[w["pure"] & ~w["post_cue"]]
    print("\nusable windows (pure, not post-cue) by kind and label")
    print(usable.groupby(["kind", "label"]).size().to_string())
    print(f"\ntask-free windows (for the rest model): {int(w['task_free'].sum())}")
    return 0


def baseline(args, cfg: Config) -> int:
    hint = "The baselines need extra packages. Install them with:  pip install -e '.[baselines]'"
    try:
        from .baselines import run_baseline
    except ImportError as err:
        print(f"{err}\n{hint}")
        return 1

    if not (Path(cfg.out_dir) / args.dataset / "windows.csv").exists():
        return summary(args.dataset, cfg)
    options = dict(seed=args.seed)
    if args.method == "kmeans":
        options["features"] = args.features
    else:
        options.update(epochs=args.epochs, device=args.device)
    subjects = [f"{s:03d}" for s in args.subjects] if args.subjects else None
    try:
        table = run_baseline(cfg.out_dir, args.dataset, args.method, role=args.role,
                             subjects=subjects, results_dir=args.results_dir, **options)
    except ImportError as err:
        print(f"{err}\n{hint}")
        return 1
    shown = table.drop(columns=["features"], errors="ignore")
    counts = [c for c in shown.columns if c == "k" or c == "best_epoch" or c.startswith("n_")]
    shown[counts] = shown[counts].round().astype("Int64")
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(shown.to_string(index=False))
    return 0


CLUSTER_COLUMNS = ["subject", "cluster", "n", "rest_ratio", "span_s", "n_episodes", "s2_share_ratio",
                   "s2_span_s", "s2_rest_ratio", "art_level", "art_feature", "art_ref", "auc_eye_rest",
                   "auc_clean", "eye_sim", "eye_run_sim", "hf_ratio", "cue_enrich", "peak", "veto", "misses",
                   "candidate", "top_tag", "purity"]


def discover(args, cfg: Config) -> int:
    try:
        from .discovery import DiscoveryConfig, run_discovery
    except ImportError as err:
        print(f"{err}\nDiscovery needs scikit-learn. Install it with:  pip install -e '.[baselines]'")
        return 1
    if not (Path(cfg.out_dir) / args.dataset / "windows.csv").exists():
        return summary(args.dataset, cfg)
    dcfg = DiscoveryConfig(novelty=args.novelty, k=args.k, max_rest_ratio=args.max_rest_ratio,
                           novelty_percentile=args.novelty_percentile,
                           n_components=args.components, min_run_s=args.min_run_s,
                           eye_veto=args.eye_veto, recentre=args.recentre, rest_source=args.rest, seed=args.seed)
    subjects = [f"{s:03d}" for s in args.subjects] if args.subjects else None
    clusters, table, fates = run_discovery(cfg.out_dir, args.dataset, role=args.role, subjects=subjects,
                                           results_dir=args.results_dir, cfg=dcfg)
    # Last row: counts are totals, everything else a mean.
    last = table.drop(columns=["eye_cleaned"]).mean(numeric_only=True).to_dict()
    counts = ["n_states", "n_candidates"]
    last.update({c: table[c].sum() for c in counts}, subject="all", k=table["k"].iloc[0])
    for col in ("artifact_vetoed", "task_kept"):
        if col in table:
            parts = [list(map(int, v.split("/"))) for v in table[col].dropna()]
            last[col] = f"{sum(p[0] for p in parts)}/{sum(p[1] for p in parts)}"
    table = pd.concat([table, pd.DataFrame([last])], ignore_index=True)
    counts.append("k")
    table[counts] = table[counts].round().astype("Int64")
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.float_format", "{:.2f}".format):
        if len(clusters):
            print("\nstates (fitted on the first session; s2_* are the second session)")
            print(clusters[[c for c in CLUSTER_COLUMNS if c in clusters.columns]].to_string(index=False))
        print("\nper subject")
        print(table.to_string(index=False, na_rep=""))
    from .plant import planted_summary, planted_verdict
    prepared = Path(cfg.out_dir) / args.dataset / "config.json"
    how = json.loads(prepared.read_text()) if prepared.exists() else {}
    if how.get("plant", {}).get("enabled", False):
        eye_removed = bool(how.get("eog_regression")) and how.get("eog_regression_scale", 1.0) >= 1.0
        planted = planted_summary(fates, clusters, n_subjects=int((table["subject"] != "all").sum()),
                                  eye_removed=eye_removed)
        planted.to_csv(Path(args.results_dir) / "planted.csv", index=False)
        print("\nplanted states, counted in windows (a brain state should be kept, an artifact vetoed)")
        with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
            print(planted.to_string(index=False, na_rep=""))
        v = planted_verdict(fates, eye_removed)
        for truth, want in (("artifact", "vetoed"), ("brain", "kept")):
            d = v[truth]
            if d["placed"]:
                print(f"planted {truth} windows that landed in a state: {d[want]} of {d['placed']} {want} "
                      f"({100 * d[want] / d['placed']:.0f} %); {d['windows'] - d['placed']} of {d['windows']} "
                      f"landed in no state")
            else:
                print(f"planted {truth} windows: none of {d['windows']} landed in a state")
        if v["unplanted"]["windows"]:
            print(f"for comparison, {100 * v['unplanted']['kept'] / v['unplanted']['windows']:.0f} % of the windows "
                  f"of trials with nothing planted landed in a kept state")
        if eye_removed:
            print("planted_eye was subtracted again by the eye removal, so it is not counted as an artifact here")
    return 0


def artifact_check(args, cfg: Config) -> int:
    try:
        from .discovery import run_flagged_trials
    except ImportError as err:
        print(f"{err}\nThis needs scikit-learn. Install it with:  pip install -e '.[baselines]'")
        return 1
    if not (Path(cfg.out_dir) / args.dataset / "windows.csv").exists():
        return summary(args.dataset, cfg)
    subjects = [f"{s:03d}" for s in args.subjects] if args.subjects else None
    table, pooled = run_flagged_trials(cfg.out_dir, args.dataset, role=args.role, subjects=subjects,
                                       results_dir=args.results_dir, seed=args.seed)
    if table.empty:
        print("No wide-band copy for this dataset, so there are no artifact features to check.")
        return 1
    shown = ["subject", "session", "n_trials", "flagged_trials", "auc", "level", "feature",
             "auc_trial", "level_trial", "feature_trial"]
    print("\nartifact features against the trials the dataset marks as contaminated")
    print("(auc, level: windows inside the task period; *_trial: the worst window anywhere in the trial)")
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print(table[shown].to_string(index=False, na_rep=""))
    print(f"\nmean over sessions: per window auc {table['auc'].mean():.2f}, level {table['level'].mean():.2f}; "
          f"per trial auc {table['auc_trial'].mean():.2f}, level {table['level_trial'].mean():.2f} "
          f"(eye channels alone {table['auc_trial_eye'].mean():.2f}, the rest alone "
          f"{table['auc_trial_other'].mean():.2f})")
    if not np.isnan(pooled["auc_trial"]):
        print(f"all {pooled['n_sessions']} sessions pooled, each scored by a classifier fitted on the others: "
              f"per trial auc {pooled['auc_trial']:.2f} ({pooled['flagged_trials']} marked of {pooled['n_trials']} trials)")
    return 0


def parity(args, cfg: Config) -> int:
    try:
        from .parity import STEPS, run_ladder
    except ImportError as err:
        print(f"{err}\nThis needs scikit-learn. Install it with:  pip install -e '.[baselines]'")
        return 1
    if not (Path(cfg.out_dir) / args.dataset / "windows.csv").exists():
        return summary(args.dataset, cfg)
    subjects = [f"{s:03d}" for s in args.subjects] if args.subjects else None
    from .discovery import DiscoveryConfig
    table, clusters = run_ladder(cfg.out_dir, args.dataset, role=args.role, subjects=subjects,
                                 results_dir=args.results_dir, cfg=DiscoveryConfig(recentre=args.recentre, rest_source=args.rest))
    measures = [c for c in ("n_states", "ari_s1", "ari_s2", "ami_s1", "ami_s2") if c in table]
    print("\nclass agreement, from the baseline to discovery one step at a time (mean over subjects)")
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(table.groupby("step")[measures].mean().loc[STEPS].to_string(na_rep=""))
        print("\nfirst-session ARI per subject")
        print(table.pivot(index="step", columns="subject", values="ari_s1").loc[STEPS].to_string(na_rep=""))
    counts = clusters.groupby("subject")[["rest_calibration", "rest_between", "task"]].first()
    print("\nwindows per subject, first session: rest in the calibration runs, rest between trials, task")
    print(counts.to_string())
    shown = clusters[clusters["n_task"] >= 30].sort_values(["subject", "purity"], ascending=[True, False])
    print("\ndiscovery's clusters that hold at least 30 task windows "
          "(ratio: how common in that kind of rest; 1 = as common as anywhere)")
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print(shown[["subject", "cluster", "n_task", "task_share", "top_class", "purity", "rest_ratio",
                     "ratio_calibration", "ratio_between", "state"]].to_string(index=False, na_rep=""))
    return 0


def rest_check(args, cfg: Config) -> int:
    try:
        from .restcheck import run_rest_check
    except ImportError as err:
        print(f"{err}\nThis needs scikit-learn. Install it with:  pip install -e '.[baselines]'")
        return 1
    if not (Path(cfg.out_dir) / args.dataset / "windows.csv").exists():
        return summary(args.dataset, cfg)
    subjects = [f"{s:03d}" for s in args.subjects] if args.subjects else None
    from .discovery import DiscoveryConfig
    by_delay, table = run_rest_check(cfg.out_dir, args.dataset, role=args.role, subjects=subjects,
                                     results_dir=args.results_dir, cfg=DiscoveryConfig(recentre=args.recentre, rest_source=args.rest))
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\nper subject (agreement between a window's cluster and ...; 0 = none)")
        print("  task: its own class, for task windows   after / before: the class of the trial before / after,")
        print("  for rest windows between trials   drift: the run it is in")
        mean = table.mean(numeric_only=True).to_dict()
        mean["subject"] = "mean"
        print(pd.concat([table, pd.DataFrame([mean])], ignore_index=True).to_string(index=False, na_rep=""))
        timed = by_delay.dropna(subset=["delay_s"])
        print("\nrest windows between trials, by seconds from the end of the task to the start of the window")
        print("(mean over subjects; `before` is the chance level)")
        print(timed.groupby("delay_s").agg(n=("n", "sum"), after=("after", "mean"), before=("before", "mean"))
              .to_string(na_rep=""))
    return 0


def encoder_check(args, cfg: Config) -> int:
    """Build the encoder for a prepared dataset and push real windows through it."""
    try:
        import torch

        from .eegnet import pick_device
        from .encoder import Encoder, count_parameters, distance_adjacency
    except ImportError as err:
        print(f"{err}\nThis needs PyTorch. Install it with:  pip install -e '.[baselines]'")
        return 1
    from .store import WindowStore
    if not (Path(cfg.out_dir) / args.dataset / "windows.csv").exists():
        return summary(args.dataset, cfg)
    store = WindowStore(cfg.out_dir, args.dataset)
    names, sfreq = store.channels(0), store.sfreq(0)
    adjacency = distance_adjacency(names)
    degree = (adjacency > 0).sum(axis=1)
    device = pick_device(args.device)
    print(f"{args.dataset}: {len(names)} electrodes at {sfreq:g} Hz; each tied to {degree.min()}-{degree.max()} "
          f"neighbours (median {int(np.median(degree))}); running on {device}")
    rng = np.random.default_rng(args.seed)
    picks = np.sort(rng.choice(len(store), size=min(args.windows, len(store)), replace=False))
    x = torch.tensor(np.asarray(store.batch(picks)), dtype=torch.float32)
    a = torch.tensor(adjacency).to(device)
    rows = []
    for variant, edges in (("full", "distance"), ("full", "correlation"), ("cnn_only", "distance"),
                           ("gnn_only", "distance")):
        torch.manual_seed(args.seed)
        model = Encoder(sfreq=sfreq, variant=variant, edges=edges).to(device).eval()
        out, t0 = [], time.time()
        with torch.no_grad():
            for i in range(0, len(x), 256):
                out.append(model(x[i: i + 256].to(device), a).cpu())
        out = torch.cat(out)
        rows.append(dict(variant=variant, edges=edges, parameters=count_parameters(model),
                         embedding=f"{out.shape[0]} x {out.shape[1]}", finite=bool(torch.isfinite(out).all()),
                         windows_per_s=int(len(x) / max(time.time() - t0, 1e-6))))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nThe weights are untrained: this checks that the encoder builds and runs on this data, nothing more.")
    return 0 if all(r["finite"] for r in rows) else 1


def pretrain_command(args, cfg: Config) -> int:
    try:
        from .pretrain import PretrainConfig, pretrain
    except ImportError as err:
        print(f"{err}\nThis needs PyTorch and scikit-learn. Install them with:  pip install -e '.[baselines]'")
        return 1
    settings = PretrainConfig(variant=args.variant, edges=args.edges, target=args.target, epochs=args.epochs,
                              steps=args.steps,
                              batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=args.device)
    name = args.name or "_".join([args.variant, args.target] + ([args.edges] if args.edges != "distance" else []))
    path = Path(args.models_dir) / f"{name}_seed{args.seed}.pt"
    checkpoint = pretrain(args.data, cfg.out_dir, path, settings)
    last = checkpoint["history"][-1]
    print(f"\n{path}: {checkpoint['parameters']} parameters, {args.epochs} epochs")
    print("explained on held-out subjects (0 = guessing the mean, 1 = perfect): "
          + ", ".join(f"{k} {v:.2f}" for k, v in last.items() if k not in ("epoch", "train_loss", "seconds", "waiting_for_data", "windows_per_s")))
    return 0


def probe_command(args, cfg: Config) -> int:
    try:
        from .pretrain import probe
    except ImportError as err:
        print(f"{err}\nThis needs PyTorch and scikit-learn. Install them with:  pip install -e '.[baselines]'")
        return 1
    if not (Path(cfg.out_dir) / args.dataset / "windows.csv").exists():
        return summary(args.dataset, cfg)
    table = probe(cfg.out_dir, args.dataset, args.models, role=args.role, device=args.device, seed=args.seed,
                  results_dir=args.results_dir)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\nlinear probe: fitted on the first day's task windows, tested on the second day's")
        print("\nshare of test trials correct, per subject")
        print(table.pivot(index="model", columns="subject", values="trial_acc").to_string())
        print("\nmean over subjects")
        print(table.groupby("model")[["window_acc", "trial_acc", "chance"]].mean()
              .sort_values("trial_acc", ascending=False).to_string())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eegstates")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prep", "summary", "baseline", "discover", "artifact-check", "parity", "rest-check", "encoder", "probe"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True, choices=sorted(LOADERS))
        p.add_argument("--config", default=None, help="YAML file; defaults are used without it")
        p.add_argument("--out-dir", default=None)
        if name == "prep":
            p.add_argument("--subjects", type=int, nargs="+", default=None)
            p.add_argument("--raw-dir", default=None,
                           help="use only the files in this folder; never download")
            p.add_argument("--eog-regression", action="store_true",
                           help="subtract eye activity from the EEG first; needs its own --out-dir")
            p.add_argument("--eog-regression-scale", type=float, default=None,
                           help="with --eog-regression: subtract only this fraction, to test the veto")
            p.add_argument("--plant", action="store_true",
                           help="plant known states into the recordings, to test the veto; needs its own --out-dir")
        if name == "baseline":
            p.add_argument("--method", required=True, choices=["kmeans", "eegnet"])
            p.add_argument("--features", default="bandpower", choices=["bandpower", "riemann"],
                           help="kmeans only")
            p.add_argument("--role", default="train", choices=["train", "test", "all"],
                           help="which subjects to score; held-out ones only with 'test' or 'all'")
            p.add_argument("--subjects", type=int, nargs="+", default=None)
            p.add_argument("--epochs", type=int, default=150, help="eegnet only")
            p.add_argument("--device", default="auto", help="eegnet only: auto, cpu, mps, cuda")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--results-dir", default="results/baselines")
        if name in ("discover", "parity", "rest-check"):
            p.add_argument("--recentre", default="session", choices=["session", "run"],
                           help="measure the features from the whole session's rest, or from each run's own")
        if name == "probe":
            p.add_argument("--models", nargs="*", default=[], help="checkpoints written by pretrain")
            p.add_argument("--role", default="train", choices=["train", "test", "all"])
            p.add_argument("--device", default="auto")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--results-dir", default="results/probe")
        if name == "encoder":
            p.add_argument("--windows", type=int, default=2000, help="how many windows to push through")
            p.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
            p.add_argument("--seed", type=int, default=0)
        if name in ("discover", "parity", "rest-check"):
            p.add_argument("--rest", default="all", choices=["all", "block"],
                           help="judge states against every idle window, or only the recording's own rest block")
        if name in ("parity", "rest-check"):
            p.add_argument("--role", default="train", choices=["train", "test", "all"])
            p.add_argument("--subjects", type=int, nargs="+", default=None)
            p.add_argument("--results-dir", default="results/parity" if name == "parity" else "results/rest_check")
        if name == "artifact-check":
            p.add_argument("--role", default="train", choices=["train", "test", "all"])
            p.add_argument("--subjects", type=int, nargs="+", default=None)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--results-dir", default="results/artifact_check")
        if name == "discover":
            p.add_argument("--role", default="train", choices=["train", "test", "all"],
                           help="which subjects to run; held-out ones only with 'test' or 'all'")
            p.add_argument("--subjects", type=int, nargs="+", default=None)
            p.add_argument("--novelty", default="cluster", choices=["cluster", "window"],
                           help="cluster: keep clusters that are rare during rest (default). "
                                "window: keep windows far from rest, then cluster them")
            p.add_argument("--k", type=int, default=None,
                           help="number of clusters; default 12 in cluster mode, by silhouette in window mode")
            p.add_argument("--max-rest-ratio", type=float, default=0.5,
                           help="cluster mode: a state occurs in rest at most this often, relative to average")
            p.add_argument("--novelty-percentile", type=float, default=95.0,
                           help="window mode: windows beyond this percentile of rest distances are novel")
            p.add_argument("--components", type=int, default=20, help="PCA dimensions of the embedding")
            p.add_argument("--min-run-s", type=float, default=3.0, help="median stretch needed for 'sustained'")
            p.add_argument("--eye-veto", default="auto", choices=["auto", "on", "off"],
                           help="may the eye channels veto a state? auto: yes, unless the data is eye-cleaned")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--results-dir", default="results/discovery")
    p = sub.add_parser("pretrain")
    p.add_argument("--data", nargs="+", required=True,
                   help="datasets to train on: a name, or name@folder for one prepared somewhere else")
    p.add_argument("--config", default=None)
    p.add_argument("--out-dir", default=None, help="where datasets given by name alone were prepared")
    p.add_argument("--variant", default="full", choices=["full", "cnn_only", "gnn_only"])
    p.add_argument("--edges", default="distance", choices=["distance", "correlation"])
    p.add_argument("--target", default="power", choices=["power", "signal", "both"],
                   help="what to rebuild at the hidden places: rhythm strength, the raw signal, or both")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=500, help="batches per epoch")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--name", default=None, help="file name for the checkpoint; the variant by default")
    p.add_argument("--models-dir", default="models")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.command == "prep":
        if args.raw_dir:
            cfg.datasets[args.dataset].raw_dir = args.raw_dir
        if args.eog_regression:
            cfg.eog_regression = True
        if args.eog_regression_scale is not None:
            cfg.eog_regression_scale = args.eog_regression_scale
        if args.plant:
            cfg.plant.enabled = True
        return prep(args.dataset, cfg, args.subjects)
    if args.command == "baseline":
        return baseline(args, cfg)
    if args.command == "discover":
        return discover(args, cfg)
    if args.command == "artifact-check":
        return artifact_check(args, cfg)
    if args.command == "parity":
        return parity(args, cfg)
    if args.command == "rest-check":
        return rest_check(args, cfg)
    if args.command == "encoder":
        return encoder_check(args, cfg)
    if args.command == "pretrain":
        return pretrain_command(args, cfg)
    if args.command == "probe":
        return probe_command(args, cfg)
    return summary(args.dataset, cfg)


if __name__ == "__main__":
    sys.exit(main())
