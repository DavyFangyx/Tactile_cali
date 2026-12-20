"""Read explicitly supplied, frozen PressureWasher row-quality artifacts.

This module never generates quality or searches legacy/external packages.
The retired origin is retained in configs/quality_provenance.json.
"""
from pathlib import Path
import numpy as np


def load_quality_file(path):
    out = {}
    with np.load(path,allow_pickle=False) as z:
        for side in ("left","right"):
            pack = tuple(z[f"{side}_{k}"] for k in ("t_us","raw_t_us","valid","fake"))
            if any(a.ndim != 1 for a in pack) or len({len(a) for a in pack}) != 1:
                raise ValueError("quality fields need one shared row space per foot")
            if not all(np.isin(a,[0,1]).all() for a in pack[2:]):
                raise ValueError("quality valid/fake must be binary")
            out[side] = pack
    return out


def load_quality_rows(date, subject, recording, *, root):
    """root directly contains date/group/recording.npz, not a package root."""
    return load_quality_file(Path(root)/date/subject/f"{recording}.npz")
