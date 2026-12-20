"""Tactile classification datasets for DomainBed.

Each dataset reads a cache prepared by domainbed/scripts/prepare_tactile.py:
  <root>/<DatasetName>/{X.npy, meta.npz, manifest.json}
X.npy is a float32 memmap of parameterized window tensors
  (N, T, C, H, W)
where T = round(hz * window_sec).  Environments are subjects.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from domainbed.datasets import MultipleDomainDataset
from domainbed.lib import splits
from domainbed import tactile_components as TC


class _TactileEnv(Dataset):
    def __init__(self, X, y, indices, sessions):
        self.X = X
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.sessions = sessions
        self.split_groups = sessions

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        # Single copy out of the read-only memmap into a writable float32 array.
        x = self.X[idx]
        if not x.flags.writeable:
            x = x.copy()
        elif x.dtype != np.float32 or not x.flags.c_contiguous:
            x = np.ascontiguousarray(x, dtype=np.float32)
        return torch.from_numpy(x), torch.tensor(int(self.y[idx]), dtype=torch.long)


class _TactileBase(MultipleDomainDataset):
    DATASET_NAME = None
    N_STEPS = 5001
    CHECKPOINT_FREQ = 100
    N_WORKERS = 0

    def __init__(self, root, test_envs, hparams):
        super().__init__()
        if root is None:
            raise ValueError("Tactile data directory (--data_dir) not specified!")
        ds_dir = os.path.join(root, self.DATASET_NAME)
        manifest_path = os.path.join(ds_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(
                f"Missing tactile cache {manifest_path}. Run "
                f"`python -m domainbed.scripts.prepare_tactile --out_dir {root} "
                f"--datasets {self.DATASET_NAME}` first.")
        with open(manifest_path, encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.input_shape = tuple(self.manifest["input_shape"])
        self.num_classes = int(self.manifest["num_classes"])
        self.classes = self.manifest.get("classes", [])
        self.config = self.manifest.get("config", {})
        meta = np.load(os.path.join(ds_dir, "meta.npz"), allow_pickle=True)
        self.y = meta["y"]
        self.sessions = meta["session"]
        self.domains = meta["domain"]
        self.X = np.load(os.path.join(ds_dir, "X.npy"), mmap_mode="r")
        self.datasets = []
        env_names, _ = self._build_environments()
        self.environments = env_names
        self._env_indices = {}
        self._env_sessions = {}
        for env in env_names:
            idx = np.where(self._effective_domains == env)[0]
            if len(idx) == 0:
                raise ValueError(f"{self.DATASET_NAME}: empty environment {env}")
            self._env_indices[env] = idx
            self._env_sessions[env] = self.sessions[idx]
            self.datasets.append(
                _TactileEnv(self.X, self.y, idx, self.sessions[idx]))

    def _build_environments(self):
        self._effective_domains = self.domains
        return list(self.ENVIRONMENTS), self.domains


class TactileSelfAction(_TactileBase):
    DATASET_NAME = "TactileSelfAction"
    ENVIRONMENTS = ["S5", "S6", "S7", "S8", "S10",
                    "S11", "S12", "S13", "S14"]


class TactileMovePortAction(_TactileBase):
    DATASET_NAME = "TactileMovePortAction"
    ENVIRONMENTS = [f"S{i}" for i in range(1, 25)]


class TactileUnderPressureAction(_TactileBase):
    DATASET_NAME = "TactileUnderPressureAction"
    ENVIRONMENTS = [f"S{i}" for i in range(1, 11)]


class TactileSelfActionSession(_TactileBase):
    """Leave-one-session-fold (cross-session) split of TactileSelfAction.

    Sessions are whole units (never split by window). All unique sessions,
    ordered by (action label, subject, session id), are assigned round-robin
    to N_FOLDS folds, so every fold contains whole sessions from all subjects
    and all actions and shares no recording session with the remaining folds.
    Each environment is one fold; ``test_envs`` selects the held-out session
    fold while the other folds are training domains.
    """
    DATASET_NAME = "TactileSelfAction"
    N_FOLDS = 5
    ENVIRONMENTS = [f"fold{i}" for i in range(5)]

    def __init__(self, root, test_envs, hparams):
        self._folds = None
        super().__init__(root, test_envs, hparams)

    def _build_environments(self):
        # Shared split tool keeps identical fold assignment and is reused by
        # pretraining/analysis split specs.
        folds = splits.session_fold_labels(
            self.sessions, self.domains, self.y, n_folds=self.N_FOLDS)
        self._effective_domains = folds
        return list(self.ENVIRONMENTS), folds


# ---------------------------------------------------------------------------
# Component-cache datasets (packed multi-component input for DomainBed)
# ---------------------------------------------------------------------------
class _ComponentEnv(Dataset):
    """One environment over a prepared component cache.

    Samples are packed into a flat float32 vector whose per-component offsets
    are described by ``component_specs`` (manifest-derived).  The Featurizer
    unpacks branches by shape/offset.
    """

    def __init__(self, cache, indices, y, sessions, component_ids):
        self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.y = y
        self.sessions = sessions
        self.split_groups = sessions
        self.component_ids = list(component_ids)
        self.component_specs, self.flat_dim = cache.packed_specs(self.component_ids)
        self._xs = []
        for cid in self.component_ids:
            xp, _ = cache.component_paths(cid)
            self._xs.append(np.load(xp, mmap_mode="r"))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        parts = []
        for xm in self._xs:
            arr = np.asarray(xm[idx], dtype=np.float32).ravel()
            parts.append(arr)
        x = np.concatenate(parts).astype(np.float32, copy=False)
        return torch.from_numpy(x), torch.tensor(int(self.y[idx]), dtype=torch.long)


class _TactileComponentBase(MultipleDomainDataset):
    DATASET_NAME = None
    CACHE_DATASET_NAME = None
    N_STEPS = 5001
    CHECKPOINT_FREQ = 100
    N_WORKERS = 0

    def __init__(self, root, test_envs, hparams):
        super().__init__()
        if root is None:
            raise ValueError("Component data directory (--data_dir) not specified!")
        cache_name = self.CACHE_DATASET_NAME or self.DATASET_NAME
        cache_dir = os.path.join(root, f"{cache_name}_components")
        self.cache = TC.ComponentCache(cache_dir)
        self.manifest = self.cache.manifest
        meta = self.cache.meta
        self.y = meta["y"]
        self.sessions = meta["session"]
        self.domains = meta["domain"]
        self.classes = self.manifest.get("source_cache", {}).get("classes", [])
        self.num_classes = int(
            self.manifest.get("source_cache", {}).get("num_classes", 0))
        if self.num_classes <= 0:
            self.num_classes = int(len(set(self.y.tolist())))
        self.config = self.manifest.get("config", {})
        requested = None
        if hparams is not None:
            requested = hparams.get("component_ids")
        self.component_ids = list(requested) if requested else list(
            self.manifest.get("selected_components", []))
        available = set(self.cache.component_ids)
        missing = [c for c in self.component_ids if c not in available]
        if missing:
            raise KeyError(f"{self.DATASET_NAME}: components not in cache: {missing}")
        self.component_specs, self.flat_dim = self.cache.packed_specs(
            self.component_ids)
        self.input_shape = (int(self.flat_dim),)
        self.tactile_component_dataset = True
        env_names, _ = self._build_environments()
        self.environments = list(env_names)
        self._env_indices = {}
        self.datasets = []
        for env in self.environments:
            idx = np.where(self._effective_domains == env)[0]
            if len(idx) == 0:
                continue
            self._env_indices[env] = idx
            self.datasets.append(
                _ComponentEnv(self.cache, idx, self.y, self.sessions[idx],
                              self.component_ids))
        if not self.datasets:
            raise ValueError(f"{self.DATASET_NAME}: no environments in cache")
        self.environments = [e for e in self.environments if e in self._env_indices]

    def _build_environments(self):
        self._effective_domains = self.domains
        return list(self.ENVIRONMENTS), self.domains


class TactileSelfActionComponents(_TactileComponentBase):
    DATASET_NAME = "TactileSelfAction"
    ENVIRONMENTS = ["S5", "S6", "S7", "S8", "S10",
                    "S11", "S12", "S13", "S14"]


class TactileMovePortActionComponents(_TactileComponentBase):
    DATASET_NAME = "TactileMovePortAction"
    ENVIRONMENTS = [f"S{i}" for i in range(1, 25)]


class TactileUnderPressureActionComponents(_TactileComponentBase):
    DATASET_NAME = "TactileUnderPressureAction"
    ENVIRONMENTS = [f"S{i}" for i in range(1, 11)]


class TactileSelfActionSessionComponents(_TactileComponentBase):
    DATASET_NAME = "TactileSelfActionSession"
    CACHE_DATASET_NAME = "TactileSelfAction"
    N_FOLDS = 5
    ENVIRONMENTS = [f"fold{i}" for i in range(5)]

    def _build_environments(self):
        folds = splits.session_fold_labels(
            self.sessions, self.domains, self.y, n_folds=self.N_FOLDS)
        self._effective_domains = folds
        return list(self.ENVIRONMENTS), folds
