"""Read windows back out of the processed runs without loading whole files.

    store = WindowStore("data/processed", "bnci2a")
    train = store.select("split == 'train' and pure and not post_cue")
    rest = store.select("split == 'discover' and task_free")
    x, row = train[0]          # x: float32 (channels, samples)

    wide = store.select("split == 'discover'", copy="wide")   # veto features
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLUMNS = {"subject": str, "session": str, "run": str}


def read_windows(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=ID_COLUMNS, keep_default_na=False,
                     na_values={"t_from_cue": [""]})
    for col in ("pure", "task_free", "post_cue"):
        if df[col].dtype != bool:
            df[col] = df[col].astype(str).str.lower() == "true"
    return df


class WindowStore:
    def __init__(self, root: str | Path, dataset: str, copy: str = "enc",
                 windows: pd.DataFrame | None = None):
        if copy not in ("enc", "wide"):
            raise ValueError("copy must be 'enc' or 'wide'")
        self.root, self.dataset, self.copy = Path(root), dataset, copy
        self.dir = self.root / dataset
        self.windows = read_windows(self.dir / "windows.csv") if windows is None else windows
        self._meta = lru_cache(maxsize=None)(self._load_meta)
        self._array = lru_cache(maxsize=64)(self._load_array)

    def select(self, query: str | None = None, copy: str | None = None) -> "WindowStore":
        """A new store over the rows matching a pandas query string."""
        df = self.windows if query is None else self.windows.query(query)
        return WindowStore(self.root, self.dataset, copy or self.copy, df.reset_index(drop=True))

    def _session_dir(self, subject: str, session: str) -> Path:
        return self.dir / f"sub-{subject}" / f"ses-{session}"

    def _load_meta(self, subject: str, session: str) -> dict:
        return json.loads((self._session_dir(subject, session) / "meta.json").read_text())

    def _load_array(self, subject: str, session: str, run: str) -> np.ndarray:
        path = self._session_dir(subject, session) / f"run-{run}_{self.copy}.npy"
        return np.load(path, mmap_mode="r")

    def meta(self, i: int = 0) -> dict:
        row = self.windows.iloc[i]
        return self._meta(row.subject, row.session)

    def sfreq(self, i: int = 0) -> float:
        meta = self.meta(i)
        if self.copy == "enc":
            return float(meta["sfreq_enc"])
        run = self.windows.iloc[i].run
        return float(next(r["sfreq_native"] for r in meta["runs"] if r["run"] == run))

    def channels(self, i: int = 0) -> list[str]:
        meta = self.meta(i)
        return meta["eeg_names"] if self.copy == "enc" else meta["wide_channels"]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        row = self.windows.iloc[i]
        meta = self._meta(row.subject, row.session)
        arr = self._array(row.subject, row.session, row.run)
        sfreq = self.sfreq(i)
        n = int(round(meta["window"]["length_s"] * sfreq))
        start = min(int(round(row.start_s * sfreq)), arr.shape[1] - n)
        return np.array(arr[:, start: start + n], dtype=np.float32), row

    def batch(self, indices) -> np.ndarray:
        """Stack windows: (len(indices), channels, samples)."""
        return np.stack([self[int(i)][0] for i in indices])

    def as_torch(self, label_column: str | None = None, classes: list[str] | None = None):
        """A torch Dataset over this store (imports torch only when called)."""
        import torch
        from torch.utils.data import Dataset

        store = self
        if label_column and classes is None:
            classes = sorted(store.windows[label_column].unique())
        lookup = {c: k for k, c in enumerate(classes or [])}

        class _Windows(Dataset):
            def __len__(self):
                return len(store)

            def __getitem__(self, i):
                x, row = store[i]
                if label_column:
                    return torch.from_numpy(x), lookup[row[label_column]]
                return torch.from_numpy(x)

        ds = _Windows()
        ds.classes = classes
        return ds
