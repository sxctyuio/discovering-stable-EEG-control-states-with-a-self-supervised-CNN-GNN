"""Command line.

    python -m eegstates prep --dataset sim
    python -m eegstates prep --dataset bnci2a --subjects 1 2
    python -m eegstates prep --dataset eegmmi --config configs/phase1.yaml
    python -m eegstates summary --dataset bnci2a
    python -m eegstates baseline --dataset bnci2a --method kmeans --features riemann
    python -m eegstates baseline --dataset bnci2a --method eegnet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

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
    subjects = subjects or all_subjects(dataset, cfg)
    failed = []
    for subject in subjects:
        try:
            for session, recordings in LOADERS[dataset].iter_sessions(subject, cfg):
                t0 = time.time()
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eegstates")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prep", "summary", "baseline"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True, choices=sorted(LOADERS))
        p.add_argument("--config", default=None, help="YAML file; defaults are used without it")
        p.add_argument("--out-dir", default=None)
        if name == "prep":
            p.add_argument("--subjects", type=int, nargs="+", default=None)
            p.add_argument("--raw-dir", default=None,
                           help="use only the files in this folder; never download")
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
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.command == "prep":
        if args.raw_dir:
            cfg.datasets[args.dataset].raw_dir = args.raw_dir
        return prep(args.dataset, cfg, args.subjects)
    if args.command == "baseline":
        return baseline(args, cfg)
    return summary(args.dataset, cfg)


if __name__ == "__main__":
    sys.exit(main())
