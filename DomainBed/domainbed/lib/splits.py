"""Shared split utilities for tactile classification, reconstruction and analysis.

All splits preserve whole recording sessions/trials on one side.  A split spec
is a JSON-serializable dict with a deterministic content hash:

  {
    "version": 1,
    "dataset": "TactileSelfAction",
    "protocol": "leave_one_subject_out | session_fold | grouped",
    "seed": 0,
    "n_samples": N,
    "env_names": ["S5", ...],
    "envs": [
      {"env_idx": 0, "env_name": "S5",
       "sample_indices": [global meta indices in env order],
       "in_local": [...], "out_local": [...],
       "in_indices": [...], "out_indices": [...],
       "groups": [...]? optional}
    ],
    "folds": [
      {"fold": 0, "test_env": 0,
       "train": [...], "val": [...], "test": [...], "test_holdout": [...]}
    ],
    "hash": "sha256..."
  }

`in_local`/`out_local` are keys into a DomainBed tactile env dataset (whose
order equals `sample_indices`); `in_indices`/`out_indices` are global indices
into meta.npz arrays.  Existing `misc.split_dataset_grouped` semantics are
reproduced exactly so the classification path does not regress.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from domainbed.lib import misc


# ---------------------------------------------------------------------------
# Grouped split (exact reproduction of misc.split_dataset_grouped logic)
# ---------------------------------------------------------------------------
def split_grouped_indices(groups, n, seed=0):
    """Return (out_keys, in_keys) preserving whole groups.

    Matches ``misc.split_dataset_grouped`` exactly for a dataset whose items
    are in the same order as ``groups``.
    """
    groups = np.asarray(groups)
    total = len(groups)
    assert n <= total
    if n == 0:
        return [], list(range(total))
    if n >= total:
        return list(range(total)), []
    uniq = sorted(set(groups.tolist()))
    rng = np.random.RandomState(seed)
    order = [uniq[i] for i in rng.permutation(len(uniq))]
    group_to_keys = {}
    for i, g in enumerate(groups.tolist()):
        group_to_keys.setdefault(g, []).append(i)
    if len(uniq) < 2:
        return [], list(range(total))
    out_keys, in_keys = [], []
    out_count = 0
    for j, g in enumerate(order):
        gkeys = group_to_keys[g]
        remaining_groups = len(order) - j
        if remaining_groups == 1:
            in_keys.extend(gkeys)
            continue
        if out_count == 0:
            take = True
        else:
            take = abs(out_count + len(gkeys) - n) < abs(out_count - n)
        if take:
            out_keys.extend(gkeys)
            out_count += len(gkeys)
        else:
            in_keys.extend(gkeys)
    if not out_keys:
        g0 = order[0]
        out_keys.extend(group_to_keys[g0])
        in_keys = [k for k in in_keys if k not in set(out_keys)]
    if not in_keys:
        gl = order[-1]
        in_keys.extend(group_to_keys[gl])
        s = set(in_keys)
        out_keys = [k for k in out_keys if k not in s]
    return out_keys, in_keys


def grouped_split_seed(trial_seed, env_idx):
    """Same seed formula as train.py: misc.seed_hash(trial_seed, env_i)."""
    return misc.seed_hash(trial_seed, env_idx)


# ---------------------------------------------------------------------------
# Session folds (exact reproduction of TactileSelfActionSession)
# ---------------------------------------------------------------------------
def session_fold_labels(sessions, domains, labels, n_folds=5):
    """Assign whole sessions to n_folds by global round-robin over sorted
    (label, domain, session).  Returns an array of strings 'fold{k}'."""
    sessions = np.asarray(sessions)
    domains = np.asarray(domains)
    labels = np.asarray(labels)
    folds = np.empty(len(labels), dtype="<U16")
    seen = set()
    k = 0
    for lab in sorted(set(labels.tolist())):
        for dom in sorted(set(domains.tolist())):
            mask = (domains == dom) & (labels == lab)
            if not np.any(mask):
                continue
            for sess in sorted(set(sessions[mask].tolist())):
                key = (dom, lab, sess)
                if key in seen:
                    continue
                seen.add(key)
                folds[mask & (sessions == sess)] = f"fold{k % n_folds}"
                k += 1
    if np.any(folds == ""):
        raise ValueError("session_fold_labels: unassigned session fold")
    return folds


# ---------------------------------------------------------------------------
# Hash / spec persistence
# ---------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def spec_core(spec):
    return {k: v for k, v in spec.items() if k != "hash"}


def compute_spec_hash(spec):
    blob = json.dumps(spec_core(spec), sort_keys=True, ensure_ascii=False,
                      default=_json_default)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def finalize_spec(spec):
    spec = dict(spec)
    spec["hash"] = compute_spec_hash(spec)
    return spec


def save_split_spec(path, spec):
    spec = finalize_spec(spec)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2, default=_json_default)
    return spec


def load_split_spec(path, verify=True):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    if verify:
        got = compute_spec_hash(spec)
        if spec.get("hash") != got:
            raise ValueError(
                f"Split hash mismatch in {path}: stored={spec.get('hash')} "
                f"recomputed={got}")
    return spec


# ---------------------------------------------------------------------------
# Build shared spec from meta arrays
# ---------------------------------------------------------------------------
def _env_assignments(dataset_name, meta, env_names, n_folds=5):
    """Return env->global index array (ascending) matching tactile datasets."""
    y = np.asarray(meta["y"])
    sessions = np.asarray(meta["session"])
    domains = np.asarray(meta["domain"])
    if dataset_name == "TactileSelfActionSession":
        labels = session_fold_labels(sessions, domains, y, n_folds=n_folds)
        env_names = list(env_names) if env_names is not None else [
            f"fold{i}" for i in range(n_folds)]
        return {env: np.where(labels == env)[0] for env in env_names}, labels
    env_names = list(env_names) if env_names is not None else sorted(
        set(domains.tolist()))
    return {env: np.where(domains == env)[0] for env in env_names}, domains


def build_shared_split_spec(dataset_name, meta, env_names=None,
                            holdout_fraction=0.2, trial_seed=0,
                            n_folds=5, uda_holdout_fraction=0.0):
    """Build a shared split spec for a tactile dataset cache.

    Env-level in/out splits are grouped by ``meta['session']`` using the same
    seed formula as train.py.  Folds mirror DomainBed's protocol:
      train       = in-splits of all envs except test_env
      val         = out-splits of all envs except test_env
      test        = in-split of test_env (DomainBed env*_in_acc)
      test_holdout= out-split of test_env (DomainBed env*_out_acc / oracle)
    """
    y = np.asarray(meta["y"])
    sessions = np.asarray(meta["session"])
    if dataset_name == "TactileSelfActionSession":
        protocol = "session_fold"
    elif dataset_name.startswith("Tactile"):
        protocol = "leave_one_subject_out"
    else:
        protocol = "grouped"
    env_indices, effective_domains = _env_assignments(
        dataset_name, meta, env_names, n_folds=n_folds)
    if env_names is None:
        env_names = list(env_indices.keys())

    envs = []
    for env_idx, env_name in enumerate(env_names):
        gidx = np.asarray(env_indices[env_name], dtype=np.int64)
        if len(gidx) == 0:
            raise ValueError(f"{dataset_name}: empty environment {env_name}")
        groups = sessions[gidx]
        out_n = int(len(gidx) * holdout_fraction)
        seed = grouped_split_seed(trial_seed, env_idx)
        out_local, in_local = split_grouped_indices(groups, out_n, seed)
        uda_local = []
        if uda_holdout_fraction > 0 and len(in_local):
            uda_n = int(len(in_local) * uda_holdout_fraction)
            in_groups = groups[np.asarray(in_local, dtype=np.int64)]
            # split the in-split again with the same seed formula as train.py
            u, i2 = split_grouped_indices(
                in_groups, uda_n,
                grouped_split_seed(trial_seed, env_idx))
            uda_local = [in_local[k] for k in u]
            in_local = [in_local[k] for k in i2]
        envs.append({
            "env_idx": env_idx,
            "env_name": str(env_name),
            "sample_indices": [int(x) for x in gidx],
            "in_local": [int(x) for x in in_local],
            "out_local": [int(x) for x in out_local],
            "in_indices": [int(gidx[k]) for k in in_local],
            "out_indices": [int(gidx[k]) for k in out_local],
            "uda_indices": [int(gidx[k]) for k in uda_local],
        })

    folds = []
    for test_env in range(len(envs)):
        train, val = [], []
        for e in envs:
            if e["env_idx"] == test_env:
                continue
            train.extend(e["in_indices"])
            val.extend(e["out_indices"])
        test = list(envs[test_env]["in_indices"])
        test_out = list(envs[test_env]["out_indices"])
        folds.append({
            "fold": test_env,
            "test_env": test_env,
            "train": sorted(train),
            "val": sorted(val),
            "test": sorted(test),
            "test_holdout": sorted(test_out),
        })

    spec = {
        "version": 1,
        "dataset": str(dataset_name),
        "protocol": protocol,
        "seed": int(trial_seed),
        "n_samples": int(len(y)),
        "holdout_fraction": float(holdout_fraction),
        "uda_holdout_fraction": float(uda_holdout_fraction),
        "n_folds": int(n_folds) if protocol == "session_fold" else None,
        "env_names": [str(x) for x in env_names],
        "envs": envs,
        "folds": folds,
    }
    return finalize_spec(spec)


def make_spec_from_selections(dataset_name, env_sample_indices, env_names,
                              selected_in_local, selected_out_local,
                              protocol="grouped", trial_seed=0,
                              holdout_fraction=0.2,
                              uda_local=None, folds=None):
    """Build a spec recording splits actually used by train.py (e.g. loaded
    or custom holdout fraction)."""
    envs = []
    for env_idx, (gidx, env_name) in enumerate(zip(env_sample_indices,
                                                   env_names)):
        gidx = [int(x) for x in gidx]
        in_local = [int(x) for x in selected_in_local[env_idx]]
        out_local = [int(x) for x in selected_out_local[env_idx]]
        uda = ([int(x) for x in uda_local[env_idx]]
               if uda_local is not None else [])
        envs.append({
            "env_idx": env_idx,
            "env_name": str(env_name),
            "sample_indices": gidx,
            "in_local": in_local,
            "out_local": out_local,
            "in_indices": [gidx[k] for k in in_local],
            "out_indices": [gidx[k] for k in out_local],
            "uda_indices": [gidx[k] for k in uda],
        })
    if folds is None:
        folds = []
        for test_env in range(len(envs)):
            train, val = [], []
            for e in envs:
                if e["env_idx"] == test_env:
                    continue
                train.extend(e["in_indices"])
                val.extend(e["out_indices"])
            folds.append({
                "fold": test_env,
                "test_env": test_env,
                "train": sorted(train),
                "val": sorted(val),
                "test": sorted(list(envs[test_env]["in_indices"])),
                "test_holdout": sorted(list(envs[test_env]["out_indices"])),
            })
    spec = {
        "version": 1,
        "dataset": str(dataset_name),
        "protocol": protocol,
        "seed": int(trial_seed),
        "n_samples": int(sum(len(e["sample_indices"]) for e in envs)),
        "holdout_fraction": float(holdout_fraction),
        "uda_holdout_fraction": None,
        "n_folds": None,
        "env_names": [str(x) for x in env_names],
        "envs": envs,
        "folds": folds,
    }
    return finalize_spec(spec)


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------
def get_fold(spec, fold_idx=0):
    folds = spec["folds"]
    if not folds:
        raise ValueError("split spec has no folds")
    for f in folds:
        if f["fold"] == fold_idx:
            return f
    raise KeyError(f"fold {fold_idx} not in split spec")


def reconstruction_indices(spec, fold_idx=None):
    """Reconstruction/pretraining indices.

    If ``fold_idx`` is given, delegate to :func:`fold_reconstruction_indices`
    (outer-fold safe: source environments only, test environment excluded).

    With ``fold_idx=None`` this returns the pooled all-environment in/out
    split (train on every env's in-split, validate on every env's out-split).
    That pooled mode includes the evaluated test subject/environment and is
    intended only for explicitly-flagged non-official full-data diagnostic
    pretraining; formal LOSO pretraining must pass ``fold_idx`` or use
    :func:`fold_reconstruction_indices`.
    """
    if fold_idx is not None:
        return fold_reconstruction_indices(spec, fold_idx)
    train, val = [], []
    for e in spec["envs"]:
        train.extend(e["in_indices"])
        val.extend(e["out_indices"])
    return sorted(train), sorted(val)


def fold_reconstruction_indices(spec, fold_idx=0):
    """Outer-fold source-domain reconstruction/pretraining indices.

    For fold ``fold_idx``:
      * train = in-splits of all environments except the fold's test env
      * val   = out-splits of all environments except the fold's test env
      * test env's in+out indices are excluded from both train and val.

    Returns ``(train_indices, val_indices)`` as sorted lists of global meta
    indices.  Raises ValueError if any test-env index leaks into train/val.
    """
    fold = get_fold(spec, fold_idx)
    test_env = int(fold["test_env"])
    test_indices = set(spec["envs"][test_env]["in_indices"]) | \
        set(spec["envs"][test_env]["out_indices"])
    train = sorted(int(x) for x in fold["train"])
    val = sorted(int(x) for x in fold["val"])
    leak = (set(train) | set(val)) & test_indices
    if leak:
        raise ValueError(
            f"fold {fold_idx}: test env {test_env} indices leak into "
            f"reconstruction train/val ({len(leak)} indices)")
    return train, val


def validate_no_group_leakage(spec, meta):
    """Assert that no session group crosses in/out or fold boundaries."""
    sessions = np.asarray(meta["session"])
    for e in spec["envs"]:
        g_in = set(sessions[e["in_indices"]].tolist())
        g_out = set(sessions[e["out_indices"]].tolist())
        if g_in & g_out:
            raise ValueError(
                f"Group leakage between in/out of {e['env_name']}: "
                f"{sorted(g_in & g_out)[:3]}")
    # Cross-env folds: test env sessions must not appear in train/val.
    for f in spec["folds"]:
        test_env = f["test_env"]
        test_idx = set(spec["envs"][test_env]["in_indices"]) | \
            set(spec["envs"][test_env]["out_indices"])
        train_idx = set(f["train"]) | set(f["val"])
        if test_idx & train_idx:
            raise ValueError(f"Fold {f['fold']} train/test index overlap")
    return True


def infer_env_names(dataset_name, meta, candidate_env_names=None,
                    n_folds=5):
    """Return environment names present in ``meta``, preserving candidate
    ordering when supplied (used for subset smoke caches)."""
    if dataset_name == "TactileSelfActionSession":
        folds = session_fold_labels(meta["session"], meta["domain"],
                                    meta["y"], n_folds=n_folds)
        present = set(folds.tolist())
        default = [f"fold{i}" for i in range(n_folds) if f"fold{i}" in present]
    else:
        present = set(np.asarray(meta["domain"]).tolist())
        default = sorted(present)
    if candidate_env_names:
        out = [e for e in candidate_env_names if e in present]
        if out:
            return out
    return default
