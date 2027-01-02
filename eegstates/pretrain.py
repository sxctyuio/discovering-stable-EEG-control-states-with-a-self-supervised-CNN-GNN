"""Phase 3: train the encoder without labels, then score it with a linear probe.

Training. Part of each window is hidden from the encoder and it has to rebuild
the missing signal. Three ways of hiding, one per window, chosen at random:

    electrodes   a fifth of the electrodes, for the whole window. The only way
                 back is through the neighbours, which is what the graph is for.
    span         0.4 s in the middle, on every electrode
    future       the last 0.5 s, on every electrode: forecasting the next
                 stretch from the current one, the pretext task of Tang et al.

What it has to rebuild (PretrainConfig.target):

    "power"   the strength of the rhythm at the hidden places: log power in four
              frequency bands, per electrode, every tenth of a second. The
              default. Imagery classes differ in rhythm strength, and rebuilding
              the raw signal turned out not to teach that: on BCI IV 2a its
              features probed at 0.54 against 0.65 for covariance features.
    "signal"  the raw signal, sample by sample
    "both"    the two losses added

Hidden samples are zeroed on the way in, and the features at those electrode
and time positions are replaced by a learned "nothing here" vector, so the
convolutions cannot leak the answer across the edge of a hidden stretch. A
small decoder turns the encoder's per-electrode, per-step output back into
the target, and the loss is the squared error at the hidden places only.

The number to watch is `explained`: 1 - error / variance of the hidden target.
0 is what guessing the mean gets; 1 is a perfect rebuild. For power the mean
is taken per band, so knowing that slow rhythms are stronger than fast ones
earns nothing. A power frame is half a second long, so at the edge of a hidden
span or of the hidden future it overlaps signal the encoder can see; only
hidden electrodes are hidden completely.

No label is used, and for a dataset with two recording days only the first is
trained on, so the second stays untouched for the replication tests.

Scoring (Gate A). The encoder is frozen. For each subject a linear classifier
is fitted on the first day's task windows and tested on the second day's. That
is the only place class labels enter. It reads the encoder's per-electrode
features averaged over the window (node_features below), because that is what
this training shapes. Alongside the trained models the probe scores two
references through the same classifier: the same network with untrained
weights (what the architecture gives for free), and covariance features (what
the hand-made pipeline gives).

Not trained yet: the last two layers of the encoder, which weigh the
electrodes and squeeze them into one 128-number embedding. Rebuilding hidden
signal never passes through them. Discovery needs that embedding, so it needs
one more objective that does (the plan's contrastive loss) and a way for a
node to know where on the head it sits.

Needs PyTorch and scikit-learn.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .baselines import sessions_of, subjects_with_role, task_windows
from .eegnet import pick_device
from .encoder import Encoder, StepBandPower, count_parameters, distance_adjacency, matched
from .features import BANDS
from .store import WindowStore

log = logging.getLogger(__name__)

KINDS = ["electrodes", "span", "future"]


@dataclass
class PretrainConfig:
    variant: str = "full"
    edges: str = "distance"
    target: str = "power"              # what to rebuild: power, signal or both
    match_size: bool = True            # ablation variants are widened to the full model's parameter count
    epochs: int = 10
    steps: int = 500                   # batches per epoch
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.01
    electrode_share: float = 0.2
    span_s: float = 0.4
    future_s: float = 0.5
    val_batches: int = 40
    seed: int = 0
    device: str = "auto"
    datasets: list[str] = field(default_factory=list)


class Pretrainer(nn.Module):
    """The encoder plus what training needs and nothing later uses: the stand-in
    vector for hidden positions and the decoders back to signal and to power."""

    def __init__(self, encoder: Encoder, target: str = "power", samples_per_step: int = 16):
        super().__init__()
        if target not in ("power", "signal", "both"):
            raise ValueError("target must be power, signal or both")
        dim = encoder.config["dim"]
        self.encoder, self.target, self.samples_per_step = encoder, target, samples_per_step
        self.token = nn.Parameter(torch.zeros(dim))
        if target in ("signal", "both"):
            self.decode = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, samples_per_step))
        if target in ("power", "both"):
            self.band_power = StepBandPower(encoder.config["sfreq"])
            self.decode_power = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, len(BANDS)))

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor, hidden: torch.Tensor) -> dict:
        """What was rebuilt and what it should have been, for each target in use:
        out[name] = (rebuilt, truth, where it was hidden)."""
        b, c, t = x.shape
        gone = hidden.repeat_interleave(self.samples_per_step, dim=-1)
        seq, _ = self.encoder.sequence(x.masked_fill(gone, 0.0), adjacency, hidden, self.token)
        out = {}
        if self.target in ("signal", "both"):
            out["signal"] = (self.decode(seq).reshape(b, c, t), x, gone)
        if self.target in ("power", "both"):
            with torch.no_grad():
                truth = self.band_power(x)
                # Per band, over this batch: zero mean, unit spread. The model is
                # scored on what varies, not on each band's usual level.
                truth = (truth - truth.mean(dim=(0, 1, 2), keepdim=True)) / truth.std(dim=(0, 1, 2), keepdim=True).clamp_min(1e-6)
            out["power"] = (self.decode_power(seq), truth, hidden.unsqueeze(-1).expand_as(truth))
        return out


def make_masks(batch: int, electrodes: int, steps: int, step_s: float, cfg: PretrainConfig,
               generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """(hidden, kind): hidden is (batch, electrodes, steps), true where the input
    is hidden; kind is the index into KINDS of each window's way of hiding."""
    hidden = torch.zeros(batch, electrodes, steps, dtype=torch.bool)
    kind = torch.randint(0, len(KINDS), (batch,), generator=generator)
    span = max(1, int(round(cfg.span_s / step_s)))
    future = max(1, int(round(cfg.future_s / step_s)))
    n_hide = max(1, int(round(cfg.electrode_share * electrodes)))
    for i in range(batch):
        if kind[i] == 0:
            hidden[i, torch.randperm(electrodes, generator=generator)[:n_hide]] = True
        elif kind[i] == 1:
            start = int(torch.randint(1, max(2, steps - span - future), (1,), generator=generator))
            hidden[i, :, start: start + span] = True
        else:
            hidden[i, :, steps - future:] = True
    return hidden, kind


def explained(truth: torch.Tensor, rebuilt: torch.Tensor, gone: torch.Tensor, kind: torch.Tensor) -> dict[str, float]:
    """Per way of hiding: 1 - squared error / variance, over the hidden places."""
    out = {}
    shape = (-1,) + (1,) * (gone.dim() - 1)
    for k, name in enumerate(KINDS):
        m = gone & (kind == k).view(shape).to(gone.device)
        if m.any():
            target = truth[m]
            out[name] = float(1 - ((rebuilt[m] - target) ** 2).mean() / target.var().clamp_min(1e-8))
    return out


class Source:
    """One dataset's training and validation windows, with its electrode graph."""

    def __init__(self, spec: str, default_dir: str, device: torch.device):
        name, _, folder = spec.partition("@")
        self.name = name
        store = WindowStore(folder or default_dir, name)
        keep = []
        for role in ("train", "val"):
            for subject in subjects_with_role(store, role):
                first, _ = sessions_of(store, subject)
                keep.append((subject, first, role))
        w = store.windows
        chosen = pd.Series("", index=w.index)
        for subject, session, role in keep:
            chosen[(w["subject"] == subject) & (w["session"] == session)] = role
        self.store = store
        self.train = np.flatnonzero((chosen == "train").to_numpy())
        self.val = np.flatnonzero((chosen == "val").to_numpy())
        if len(self.train) == 0:
            raise ValueError(f"no training windows in {name}; has prep been run?")
        self.sfreq = store.sfreq(int(self.train[0]))
        self.names = store.channels(int(self.train[0]))
        self.adjacency = torch.tensor(distance_adjacency(self.names)).to(device)
        # For fast loading: each window's recording file and first sample, as plain
        # arrays, so a batch needs no table lookups.
        self.samples = int(round(store.meta(int(self.train[0]))["window"]["length_s"] * self.sfreq))
        keys = (w["subject"].astype(str) + "/" + w["session"].astype(str) + "/" + w["run"].astype(str)).to_numpy()
        self.file_of, self.files = pd.factorize(keys)
        self.start = np.round(w["start_s"].to_numpy() * self.sfreq).astype(np.int64)
        self._open: dict[int, np.ndarray] = {}

    def _array(self, code: int) -> np.ndarray:
        arr = self._open.get(code)
        if arr is None:
            subject, session, run = self.files[code].split("/")
            arr = np.load(self.store.dir / f"sub-{subject}" / f"ses-{session}" / f"run-{run}_enc.npy", mmap_mode="r")
            self._open[code] = arr
        return arr

    def batch(self, indices: np.ndarray) -> torch.Tensor:
        """(len(indices), electrodes, samples), the same values WindowStore.batch gives."""
        indices = np.sort(indices)
        out = np.empty((len(indices), len(self.names), self.samples), dtype=np.float32)
        for j, i in enumerate(indices):
            arr = self._array(int(self.file_of[i]))
            a = min(int(self.start[i]), arr.shape[1] - self.samples)
            out[j] = arr[:, a: a + self.samples]
        return torch.from_numpy(out)


class Feeder:
    """Loads training batches on a second thread while the network works on the
    current one. The order of batches is fixed by the seed, as before."""

    def __init__(self, sources: list[Source], weights: np.ndarray, batch_size: int, total: int, seed: int):
        self.queue: queue.Queue = queue.Queue(maxsize=8)
        self.error: BaseException | None = None

        def work():
            rng = np.random.default_rng(seed)
            try:
                for _ in range(total):
                    k = int(rng.choice(len(sources), p=weights))
                    source = sources[k]
                    picks = rng.choice(source.train, size=min(batch_size, len(source.train)), replace=False)
                    self.queue.put((k, source.batch(picks)))
            except BaseException as err:           # hand the failure to the training thread
                self.error = err
                self.queue.put(None)

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def next(self) -> tuple[int, torch.Tensor]:
        item = self.queue.get()
        if item is None:
            raise RuntimeError("loading a training batch failed") from self.error
        return item


def build_encoder(cfg: PretrainConfig, sfreq: float) -> Encoder:
    full = Encoder(sfreq=sfreq, variant="full", edges=cfg.edges)
    if cfg.variant == "full" or not cfg.match_size:
        return full if cfg.variant == "full" else Encoder(sfreq=sfreq, variant=cfg.variant, edges=cfg.edges)
    return matched(cfg.variant, count_parameters(full), sfreq=sfreq, edges=cfg.edges)


def pretrain(specs: list[str], default_dir: str, path: str | Path, cfg: PretrainConfig | None = None) -> dict:
    """Train on the given datasets ("name" or "name@folder") and save a checkpoint."""
    cfg = cfg or PretrainConfig()
    cfg.datasets = list(specs)
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    sources = [Source(spec, default_dir, device) for spec in specs]
    rates = {s.sfreq for s in sources}
    if len(rates) != 1:
        raise ValueError(f"the datasets differ in sampling rate: {sorted(rates)}")
    sfreq = rates.pop()
    model = Pretrainer(build_encoder(cfg, sfreq), cfg.target).to(device)
    main = "power" if cfg.target in ("power", "both") else "signal"
    step_s = model.samples_per_step / sfreq
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=cfg.lr, total_steps=cfg.epochs * cfg.steps)
    weights = np.array([len(s.train) for s in sources], dtype=float)
    weights /= weights.sum()
    log.info("%s rebuilding %s, %d parameters, on %s; training windows: %s", cfg.variant, cfg.target,
             count_parameters(model.encoder), device,
             ", ".join(f"{s.name} {len(s.train)} ({len(s.names)} electrodes)" for s in sources))

    def run(source: Source, x: torch.Tensor, train: bool) -> tuple[float, dict]:
        x = x.to(device)
        hidden, kind = make_masks(len(x), x.shape[1], x.shape[2] // model.samples_per_step, step_s, cfg, generator)
        hidden = hidden.to(device)
        parts = model(x, source.adjacency, hidden)
        loss = sum(((rebuilt - truth) ** 2)[gone].mean() for rebuilt, truth, gone in parts.values())
        if train:
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        scores = {}
        for name, (rebuilt, truth, gone) in parts.items():
            for k, v in explained(truth.detach(), rebuilt.detach(), gone, kind).items():
                scores[k if name == main else f"{k}_{name}"] = v
        return float(loss.detach()), scores

    feeder = Feeder(sources, weights, cfg.batch_size, cfg.epochs * cfg.steps, cfg.seed)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        t0, losses, waited = time.time(), [], 0.0
        model.train()
        for _ in range(cfg.steps):
            t1 = time.time()
            k, x = feeder.next()
            waited += time.time() - t1
            losses.append(run(sources[k], x, train=True)[0])
        trained = time.time() - t0
        model.eval()
        row = dict(epoch=epoch, train_loss=float(np.mean(losses)), seconds=round(trained, 1),
                   waiting_for_data=round(waited, 1), windows_per_s=round(cfg.steps * cfg.batch_size / trained))
        with torch.no_grad():
            for source in sources:
                pool = source.val if len(source.val) else source.train
                scores = [run(source, source.batch(rng.choice(pool, size=min(cfg.batch_size, len(pool)), replace=False)),
                              train=False)[1] for _ in range(cfg.val_batches)]
                for name in sorted({k for s in scores for k in s}, key=lambda k: (k.count("_"), KINDS.index(k.split("_")[0]))):
                    row[f"{source.name}_{name}"] = float(np.mean([s[name] for s in scores if name in s]))
        history.append(row)
        timing = ("epoch", "train_loss", "seconds", "waiting_for_data", "windows_per_s")
        log.info("epoch %d/%d  loss %.3f  explained on held-out subjects: %s  (%.0f s, %d windows/s; %.0f s of it "
                 "waiting for data)", epoch, cfg.epochs, row["train_loss"],
                 "  ".join(f"{k} {v:.2f}" for k, v in row.items() if k not in timing),
                 row["seconds"], row["windows_per_s"], row["waiting_for_data"])

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(encoder=model.encoder.config, state=model.encoder.state_dict(),
                      pretrainer=model.state_dict(), config=asdict(cfg), history=history,
                      parameters=count_parameters(model.encoder))
    torch.save(checkpoint, path)
    path.with_suffix(".json").write_text(json.dumps(dict(encoder=model.encoder.config, config=asdict(cfg),
                                                         parameters=checkpoint["parameters"], history=history), indent=2))
    log.info("wrote %s", path)
    return checkpoint


def load_encoder(path: str | Path, device: torch.device | str = "cpu", trained: bool = True) -> Encoder:
    """The encoder of a checkpoint. trained=False gives the same network with
    fresh random weights: the reference for what training added."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = Encoder(**checkpoint["encoder"])
    if trained:
        model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


@torch.no_grad()
def node_features(model: Encoder, x: np.ndarray, adjacency: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    """Per window: every electrode's features averaged over the window, side by
    side (electrodes * dim numbers). Which electrode is which is kept."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(x), batch_size):
        seq, _ = model.sequence(torch.from_numpy(np.ascontiguousarray(x[i: i + batch_size])).float().to(device), adjacency)
        out.append(seq.mean(dim=2).flatten(1).cpu().numpy())
    return np.concatenate(out)


def _trial_accuracy(proba: np.ndarray, classes: np.ndarray, labels: np.ndarray, trials: np.ndarray) -> float:
    frame = pd.DataFrame(proba, columns=classes).groupby(trials).mean()
    truth = pd.Series(labels).groupby(trials).first()
    return float((frame.idxmax(axis=1) == truth).mean())


def probe(out_dir: str, dataset: str, models: list[str], role: str = "train", device: str = "auto",
          seed: int = 0, results_dir: str = "results/probe") -> pd.DataFrame:
    """Linear probe, first day to second day, per subject, for each checkpoint and
    the two references. One row per subject and model."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .features import window_features

    store = WindowStore(out_dir, dataset)
    subjects = subjects_with_role(store, role)
    if not subjects:
        raise ValueError(f"no '{role}' subjects in {dataset}; has prep been run?")
    dev = pick_device(device)
    adjacency = torch.tensor(distance_adjacency(store.channels(0))).to(dev)
    encoders, done = {}, set()
    for path in models:
        encoders[Path(path).stem] = load_encoder(path, dev)
        # The same network with untrained weights, once per design: what that design gives for free.
        config = torch.load(path, map_location="cpu", weights_only=False)["encoder"]
        design = (config["variant"], config["edges"], config["dim"])
        if design not in done:
            done.add(design)
            torch.manual_seed(seed)
            encoders[f"untrained {config['variant']}"] = load_encoder(path, dev, trained=False)

    rows = []
    for subject in subjects:
        first, later = sessions_of(store, subject)
        if not later:
            raise ValueError(f"{dataset} subject {subject} has one session; the probe needs two")
        x1, y1, _, sfreq = task_windows(store, subject, first)
        x2, y2, trials2, _ = task_windows(store, subject, later[0])
        chance = float(pd.Series(y2).value_counts(normalize=True).max())
        features = {name: (node_features(model, x1, adjacency), node_features(model, x2, adjacency))
                    for name, model in encoders.items()}
        features["covariance features"] = (window_features(x1, sfreq, "riemann"), window_features(x2, sfreq, "riemann"))
        for name, (f1, f2) in features.items():
            # The same classifier for every kind of feature: scale, keep the 100 strongest
            # directions, logistic regression.
            clf = make_pipeline(StandardScaler(), PCA(min(100, f1.shape[1], len(f1) - 1), random_state=seed),
                                LogisticRegression(max_iter=3000, random_state=seed)).fit(f1, y1)
            proba = clf.predict_proba(f2)
            rows.append(dict(subject=subject, model=name, window_acc=float((clf.predict(f2) == y2).mean()),
                             trial_acc=_trial_accuracy(proba, clf.classes_, y2, trials2), chance=chance,
                             n_fit=len(y1), n_test=len(y2)))
    table = pd.DataFrame(rows)
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    table.to_csv(path / f"{dataset}_{role}.csv", index=False)
    return table
