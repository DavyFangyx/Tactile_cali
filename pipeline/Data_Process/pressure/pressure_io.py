"""Consumer readers use explicit native paths or an explicit date-aware root."""
from pathlib import Path
import numpy as np

VERSIONS = {"raw_preserved":"original48","fault_repaired":"fault_repaired48",
    "denoised":"denoised48","impulse_only":"impulse_only48",
    "constant_baseline":"constant_corrected48","baseline_step_corrected":"processed48"}


def index(root):
    """Index native root/date/group/session/side.npz, never a hidden dataset/."""
    root = Path(root)
    return {(p.parts[-4],p.parts[-3],p.parts[-2],p.stem):p
            for p in sorted(root.glob("*/*/*/*.npz")) if p.stem in ("left","right")}


def load_native(path,*,version="baseline_step_corrected"):
    if version not in VERSIONS: raise ValueError("unknown pressure version")
    with np.load(path,allow_pickle=False) as z: out = {k:z[k] for k in z.files}
    out["values48"] = out[VERSIONS[version]]
    out["pressure_value_valid"] = np.isfinite(out["original48"]).all(1)&(out["original48"]>=0).all(1)
    out.update(version=version,missing=len(out["values48"])==0)
    return out


def load_pressure(root,session,side,*,date,group,version="baseline_step_corrected"):
    return load_native(index(root)[date,group,session,side],version=version)


def load_aligned(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}
