"""Electrode positions.

MNE 1.13 renamed the built-in 10-05 montage from "standard_1005" to
"colin27_1005" (same positions) and removes the old name in 1.14, so the name
is looked up instead of hard-coded.
"""

from __future__ import annotations

from functools import lru_cache

import mne


@lru_cache(maxsize=1)
def montage_1005() -> mne.channels.DigMontage:
    names = mne.channels.get_builtin_montages()
    name = "colin27_1005" if "colin27_1005" in names else "standard_1005"
    return mne.channels.make_standard_montage(name)
