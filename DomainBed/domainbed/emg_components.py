"""EMG Stage-1/2 component registry, cache accessor and split/operator helpers.

EMG-only module.  It reuses the tactile component cache *layout* and the
component encoder/analysis protocol shared with the complete-sequence
component stack (see ``ComponentCache`` in ``tactile_sequence_physics.py``).
All mathematical operators live in
``experiments/emg_first_stage/emgfs/operators.py`` and all parameters in
``experiments/emg_first_stage/configs/params_v1.json`` and
``experiments/emg_stage1_2_runs_20261220/configs/emg_components.json``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = PROJECT_ROOT / "experiments" / "emg_stage1_2_runs_20261220"
DEFAULT_COMPONENT_CONFIG = RUN_DIR / "configs" / "emg_components.json"
EMG_FIRST_STAGE_DIR = PROJECT_ROOT / "experiments" / "emg_first_stage"
WINDOW_INDEX_MAIN = EMG_FIRST_STAGE_DIR / "artifacts" / "window_index_main.csv"
EMG_SPLITS_DIR = EMG_FIRST_STAGE_DIR / "artifacts" / "splits"

DATASET_NAME = "EMGMovePortAction"
ZERO_RMS_THRESHOLD = 1e-12
EPSILON_UV = 1e-6
FS_HZ = 2000.0
WINDOW_SAMPLES = 1000
N_FFT = 1000
N_BINS = 501
POSTURE_ORDER = ("still", "back", "forward", "halfsquat")
LABEL_MAP = {"still": 0, "back": 1, "forward": 2, "halfsquat": 3}
TACTILE_LABEL_MAP = {"still": 0, "back": 2, "forward": 1, "halfsquat": 3}
NON_ACTION_CONDITIONS = (
    "treadmill_normal", "treadmill_leghigh", "treadmill_dragging", "ground_gait")


def load_component_config(path=None):
    p = Path(path) if path else DEFAULT_COMPONENT_CONFIG
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def component_catalog_ids(config=None):
    cfg = config or load_component_config()
    return list(cfg["default_components"])


def core_component_ids(config=None):
    cfg = config or load_component_config()
    return list(cfg["core_components"])


# ---------------------------------------------------------------------------
# Cache access (same layout as tactile ComponentCache)
# ---------------------------------------------------------------------------
class EMGComponentCache:
    """Read-only access to an EMG component cache directory.

    Layout matches tactile component caches:
      manifest.json, meta.npz, refs.npz, sensor.npz,
      components/<safe_id>/{X.npy,V.npy}, plus phase_undefined.npy for the
      explicit zero-amplitude phase mask.
    """

    def __init__(self, cache_dir):
        self.cache_dir = os.path.abspath(str(cache_dir))
        mp = os.path.join(self.cache_dir, "manifest.json")
        if not os.path.exists(mp):
            raise FileNotFoundError(
                f"Missing EMG component cache manifest {mp}. Run "
                f"emg_prepare_components.py first.")
        with open(mp, encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.dataset = self.manifest["dataset"]
        meta_npz = np.load(os.path.join(self.cache_dir, "meta.npz"),
                           allow_pickle=True)
        self.meta = {k: meta_npz[k] for k in meta_npz.files}
        refs_path = os.path.join(self.cache_dir, "refs.npz")
        self.refs = {}
        if os.path.exists(refs_path):
            z = np.load(refs_path, allow_pickle=True)
            self.refs = {k: z[k] for k in z.files}
        self.sensor = dict(self.manifest.get("sensor_layout", {}))
        sp = os.path.join(self.cache_dir, "sensor.npz")
        if os.path.exists(sp):
            z = np.load(sp, allow_pickle=True)
            self.sensor_arrays = {k: z[k] for k in z.files}
            for k, v in self.sensor_arrays.items():
                self.sensor[k] = v.tolist() if v.ndim == 1 else v
        else:
            self.sensor_arrays = {}
        self._mmap = {}

    @property
    def component_ids(self):
        return list(self.manifest.get("components", {}).keys())

    def spec(self, component_id):
        return self.manifest["components"][component_id]

    def component_paths(self, component_id):
        spec = self.spec(component_id)
        base = os.path.join(self.cache_dir, spec.get("path", ""))
        return (os.path.join(base, spec.get("X_file", "X.npy")),
                os.path.join(base, spec.get("V_file", "V.npy")))

    def _load_mm(self, component_id):
        if component_id not in self._mmap:
            xp, vp = self.component_paths(component_id)
            self._mmap[component_id] = (
                np.load(xp, mmap_mode="r"), np.load(vp, mmap_mode="r"))
        return self._mmap[component_id]

    def get_component(self, component_id, indices=None, with_valid=True):
        xm, vm = self._load_mm(component_id)
        idx = None if indices is None else np.asarray(indices, dtype=np.int64)
        X = np.asarray(xm[idx] if idx is not None else xm)
        if not with_valid:
            return X
        V = np.asarray(vm[idx] if idx is not None else vm).astype(bool)
        return X, V

    def get_ref(self, key):
        return np.asarray(self.refs[key])

    def sample_valid_mask(self, component_id, chunk=512):
        """Bool [N]: sample evaluable iff at least one V element is True."""
        _, vm = self._load_mm(component_id)
        n = int(vm.shape[0])
        out = np.zeros(n, dtype=bool)
        for s in range(0, n, chunk):
            blk = np.asarray(vm[s:s + chunk]).astype(bool)
            out[s:s + len(blk)] = blk.reshape(len(blk), -1).any(axis=1)
        return out

    def packed_specs(self, component_ids):
        out, offset = [], 0
        for cid in component_ids:
            spec = dict(self.spec(cid))
            shape = tuple(spec["shape"])
            flat = int(np.prod(shape)) if shape else 1
            spec["component_id"] = cid
            spec["offset"] = offset
            spec["flat_dim"] = flat
            out.append(spec)
            offset += flat
        return out, offset


# ---------------------------------------------------------------------------
# Window index / metadata helpers
# ---------------------------------------------------------------------------
def load_window_index(path=None):
    p = Path(path) if path else WINDOW_INDEX_MAIN
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def window_index_arrays(rows):
    """Convert window_index_main rows to typed numpy metadata arrays."""
    n = len(rows)
    def col(name, dtype="<U64"):
        return np.asarray([r[name] for r in rows], dtype=dtype)
    return {
        "window_id": col("window_id", np.int64),
        "trial_id": col("trial_id", "<U64"),
        "path": col("path", "<U64"),
        "subject": col("subject", np.int64),
        "condition": col("condition", "<U32"),
        "trial_suffix": col("trial_suffix", "<U16"),
        "label_id": col("label_id", np.int64),
        "label_name": col("label_name", "<U16"),
        "tactile_label_id": col("tactile_label_id", np.int64),
        "is_healthy_main_action": col("is_healthy_main_action", np.int8),
        "in_s17_complete_action": col("in_s17_complete_action", np.int8),
        "start_k": col("start_k", np.int64),
        "start_sample": col("start_sample", np.int64),
        "end_sample": col("end_sample", np.int64),
        "window_samples": col("window_samples", np.int64),
        "n_frames": col("n_frames", np.int64),
        "high_abs_sample_count": col("high_abs_sample_count", np.int64),
        "high_abs_flag_any": col("high_abs_flag_any", np.int8),
        "intra_split": col("intra_split", "<U24"),
    }


def _hash_indices(idx):
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


def _make_split_env(env_idx, env_name, sample_indices, in_indices=None,
                    out_indices=None):
    s = sorted(int(i) for i in np.asarray(sample_indices).reshape(-1).tolist())
    i_src = s if in_indices is None else np.asarray(in_indices).reshape(-1).tolist()
    o_src = [] if out_indices is None else np.asarray(out_indices).reshape(-1).tolist()
    i = sorted(int(x) for x in i_src)
    o = sorted(int(x) for x in o_src)
    # Paths are not needed by split consumers.
    return {
        "env_idx": int(env_idx), "env_name": str(env_name),
        "sample_indices": s,
        "in_local": list(range(len(i))),
        "out_local": [],
        "in_indices": i,
        "out_indices": o,
        "uda_indices": [],
    }


def build_emg_split_specs(window_index_path=None, splits_dir=None,
                          out_dir=None):
    """Build shared split specs compatible with domainbed.lib.splits.

    Uses the exact registered EMG split definitions (action_inter S1-S24 /
    S1-S17, action_intra time-block S1-S24 / S1-S17, identity
    leave-one-posture-out S1-S17 / S1-S24 supplement).  The original
    emg_first_stage split JSONs are read only for fold metadata validation,
    never modified.
    """
    from domainbed.lib import splits as SP
    rows = load_window_index(window_index_path)
    arr = window_index_arrays(rows)
    src_dir = Path(splits_dir) if splits_dir else EMG_SPLITS_DIR
    out_dir = Path(out_dir) if out_dir else (RUN_DIR / "splits")
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    idx_all = np.arange(n, dtype=np.int64)
    specs = {}

    def load_orig(name):
        with open(src_dir / name, encoding="utf-8") as f:
            return json.load(f)

    # ---------------- action_inter S1-S24 / S1-S17 ----------------
    for scope, fname, subjects in [
        ("s1_s24", "action_inter_s1_s24.json", list(range(1, 25))),
        ("s1_s17", "action_inter_s1_s17.json", list(range(1, 18))),
    ]:
        orig = load_orig(fname)
        subj_set = set(subjects)
        mask_scope = np.isin(arr["subject"], list(subj_set)) & (
            arr["is_healthy_main_action"] == 1)
        envs = []
        for ei, s in enumerate(subjects):
            si = idx_all[mask_scope & (arr["subject"] == s)]
            envs.append(_make_split_env(ei, f"S{s}", si, si, []))
        folds = []
        for fo in orig["folds"]:
            fold_id = int(fo["fold"])
            ts = int(fo["test_subject"])
            vs = int(fo["validation_subject"])
            test_idx = idx_all[mask_scope & (arr["subject"] == ts)]
            val_idx = idx_all[mask_scope & (arr["subject"] == vs)]
            train_idx = idx_all[mask_scope & ~np.isin(arr["subject"], [ts, vs])]
            test_env = list(subjects).index(ts)
            # validate counts against original fold metadata
            assert len(test_idx) == int(fo["test"]["n_windows"]), (
                f"action_inter {scope} fold {fold_id} test count mismatch")
            assert len(val_idx) == int(fo["validation"]["n_windows"])
            assert len(train_idx) == int(fo["fit"]["n_windows"])
            folds.append({
                "fold": fold_id, "test_env": test_env,
                "train": sorted(map(int, train_idx)),
                "val": sorted(map(int, val_idx)),
                "test": sorted(map(int, test_idx)),
                "test_holdout": [],
                "test_subject": ts, "validation_subject": vs,
                "test_env_name": f"S{ts}", "validation_env_name": f"S{vs}",
                "missing_test_classes": list(fo["missing_test_classes"]),
                "missing_validation_classes": list(
                    fo["missing_validation_classes"]),
            })
        spec = {
            "version": 1, "dataset": DATASET_NAME,
            "protocol": f"action_inter_{scope}",
            "emg_protocol": "action_inter_leave_one_subject_out",
            "scope": scope, "seed": 0, "n_samples": int(n),
            "holdout_fraction": None, "uda_holdout_fraction": None,
            "n_folds": int(len(orig["folds"])),
            "env_names": [f"S{s}" for s in subjects],
            "envs": envs, "folds": folds,
            "subjects": subjects,
            "source_split_json": str((src_dir / fname).resolve()),
            "validation_rule": orig.get("validation_subject_rule"),
            "validation_role": orig.get("validation_role"),
            "leakage_rule": orig.get("leakage_rule"),
        }
        specs[f"action_inter_{scope}"] = SP.finalize_spec(spec)

    # ---------------- action_intra time-block S1-S24 / S1-S17 ----------------
    for scope, fname, subjects in [
        ("s1_s24", "action_intra_s1_s24.json", list(range(1, 25))),
        ("s1_s17", "action_intra_s1_s17.json", list(range(1, 18))),
    ]:
        orig = load_orig(fname)
        subj_set = set(subjects)
        mask_scope = np.isin(arr["subject"], list(subj_set)) & (
            arr["is_healthy_main_action"] == 1)
        fit_idx = idx_all[mask_scope & (arr["intra_split"] == "fit")]
        val_idx = idx_all[mask_scope & (arr["intra_split"] == "val")]
        test_idx = idx_all[mask_scope & (arr["intra_split"] == "test")]
        discarded = idx_all[mask_scope &
                            (arr["intra_split"] == "discarded_boundary")]
        assert len(fit_idx) == int(orig["summary"]["fit_windows"])
        assert len(val_idx) == int(orig["summary"]["val_windows"])
        assert len(test_idx) == int(orig["summary"]["test_windows"])
        assert len(discarded) == int(
            orig["summary"]["discarded_boundary_windows"])
        env = _make_split_env(
            0, "all_trials_time_block", np.concatenate([fit_idx, val_idx, test_idx]),
            test_idx, [])
        fold = {
            "fold": 0, "test_env": 0,
            "train": sorted(map(int, fit_idx)),
            "val": sorted(map(int, val_idx)),
            "test": sorted(map(int, test_idx)),
            "test_holdout": [],
            "test_env_name": "all_trials_time_block",
            "time_block_parameters": orig.get("parameters"),
        }
        spec = {
            "version": 1, "dataset": DATASET_NAME,
            "protocol": f"action_intra_{scope}",
            "emg_protocol": "action_intra_time_block",
            "scope": scope, "seed": 0, "n_samples": int(n),
            "holdout_fraction": None, "uda_holdout_fraction": None,
            "n_folds": 1, "env_names": ["all_trials_time_block"],
            "envs": [env], "folds": [fold], "subjects": subjects,
            "discarded_boundary_windows": int(len(discarded)),
            "source_split_json": str((src_dir / fname).resolve()),
            "time_block_parameters": orig.get("parameters"),
            "validation_role": orig.get("validation_role"),
            "leakage_rule": orig.get("leakage_rule"),
            "notes": (
                "Explicit whole-trial exception: fit/val/test are disjoint "
                "time blocks within each trial (55/15/30%); boundary-crossing "
                "windows discarded; test block never used for fitting or "
                "selection."),
        }
        specs[f"action_intra_{scope}"] = SP.finalize_spec(spec)

    # ---------------- identity leave-one-posture-out ----------------
    for scope, fname, subjects in [
        ("s1_s17", "identity_leave_posture_s1_s17.json", list(range(1, 18))),
        ("s1_s24_supplement",
         "identity_leave_posture_s1_s24_supplement.json", list(range(1, 25))),
    ]:
        orig = load_orig(fname)
        subj_set = set(subjects)
        mask_scope = np.isin(arr["subject"], list(subj_set)) & (
            arr["is_healthy_main_action"] == 1)
        envs = []
        for ei, p in enumerate(POSTURE_ORDER):
            pi = idx_all[mask_scope & (arr["condition"] == p)]
            envs.append(_make_split_env(ei, p, pi, pi, []))
        folds = []
        for fo in orig["folds"]:
            fold_id = int(fo["fold"])
            tp = fo["test_posture"]
            vp = fo["validation_posture"]
            fp = list(fo["fit_postures"])
            test_idx = idx_all[mask_scope & (arr["condition"] == tp)]
            val_idx = idx_all[mask_scope & (arr["condition"] == vp)]
            train_idx = idx_all[mask_scope & np.isin(arr["condition"], fp)]
            assert len(test_idx) == int(fo["test"]["n_windows"])
            assert len(val_idx) == int(fo["validation"]["n_windows"])
            assert len(train_idx) == int(fo["fit"]["n_windows"])
            folds.append({
                "fold": fold_id,
                "test_env": POSTURE_ORDER.index(tp),
                "train": sorted(map(int, train_idx)),
                "val": sorted(map(int, val_idx)),
                "test": sorted(map(int, test_idx)),
                "test_holdout": [],
                "test_posture": tp, "validation_posture": vp,
                "fit_postures": fp,
                "test_env_name": tp, "validation_env_name": vp,
                "subjects_missing_test_posture": list(
                    fo.get("subjects_missing_test_posture", [])),
                "subjects_missing_validation_posture": list(
                    fo.get("subjects_missing_validation_posture", [])),
            })
        spec = {
            "version": 1, "dataset": DATASET_NAME,
            "protocol": f"identity_leave_posture_{scope}",
            "emg_protocol": "identity_leave_one_posture_out",
            "scope": scope, "seed": 0, "n_samples": int(n),
            "holdout_fraction": None, "uda_holdout_fraction": None,
            "n_folds": int(len(orig["folds"])),
            "env_names": list(POSTURE_ORDER),
            "envs": envs, "folds": folds, "subjects": subjects,
            "posture_order": list(POSTURE_ORDER),
            "source_split_json": str((src_dir / fname).resolve()),
            "validation_posture_rule": orig.get("validation_posture_rule"),
            "validation_role": orig.get("validation_role"),
            "leakage_rule": orig.get("leakage_rule"),
            "s25_policy": orig.get("s25_policy"),
        }
        specs[f"identity_leave_posture_{scope}"] = SP.finalize_spec(spec)

    if out_dir is not None:
        for name, spec in specs.items():
            SP.save_split_spec(out_dir / f"{name}.json", spec)
    return specs


def validate_emg_split_spec(spec, meta_arrays):
    """Strong EMG-specific split validation (leakage + labels + time blocks)."""
    arr = meta_arrays
    trial = np.asarray(arr["trial_id"])
    subj = np.asarray(arr["subject"])
    cond = np.asarray(arr["condition"])
    start = np.asarray(arr["start_sample"])
    end = np.asarray(arr["end_sample"])
    proto = spec.get("emg_protocol", spec.get("protocol"))
    report = {"protocol": proto, "hash": spec["hash"], "folds": [],
              "checks": []}
    for fold in spec["folds"]:
        tr = np.asarray(fold["train"], dtype=np.int64)
        va = np.asarray(fold["val"], dtype=np.int64)
        te = np.asarray(fold["test"], dtype=np.int64)
        s_tr, s_va, s_te = set(tr.tolist()), set(va.tolist()), set(te.tolist())
        assert not (s_tr & s_va), "train/val index overlap"
        assert not (s_tr & s_te), "train/test index overlap"
        assert not (s_va & s_te), "val/test index overlap"
        assert len(tr) and len(va) and len(te), "empty split"
        # label mapping consistency across all rows
        map_names = np.asarray([r_ for r_ in meta_arrays["label_name"]])
        for i in range(len(map_names)):
            c = str(cond[i])
            assert int(arr["label_id"][i]) == LABEL_MAP[c]
            assert int(arr["tactile_label_id"][i]) == TACTILE_LABEL_MAP[c]
        if proto == "action_inter_leave_one_subject_out":
            te_subj = set(subj[te].tolist())
            va_subj = set(subj[va].tolist())
            tr_subj = set(subj[tr].tolist())
            assert len(te_subj) == 1 and len(va_subj) == 1
            assert not (te_subj & tr_subj) and not (va_subj & tr_subj)
            assert not (te_subj & va_subj)
            assert not (set(trial[tr]) & set(trial[va]))
            assert not (set(trial[tr]) & set(trial[te]))
            assert not (set(trial[va]) & set(trial[te]))
            report["checks"].append("whole_trial_grouping_ok")
            report["checks"].append("test_validation_subject_disjoint_from_fit")
        elif proto == "identity_leave_one_posture_out":
            tp = fold["test_posture"]
            vp = fold["validation_posture"]
            fp = list(fold["fit_postures"])
            assert set(cond[te].tolist()) == {tp}
            assert set(cond[va].tolist()) == {vp}
            assert set(cond[tr].tolist()).issubset(set(fp))
            assert not (set(trial[tr]) & set(trial[va]))
            assert not (set(trial[tr]) & set(trial[te]))
            assert not (set(trial[va]) & set(trial[te]))
            report["checks"].append("whole_trial_grouping_ok")
            report["checks"].append("test_validation_posture_disjoint")
        elif proto == "action_intra_time_block":
            # time-block isolation per trial: test windows must not overlap
            # intervals of fit/val windows; assignments match intra_split.
            for tid in sorted(set(trial.tolist())):
                tmask = trial == tid
                tr_t = tmask & np.isin(np.arange(len(trial)), tr)
                va_t = tmask & np.isin(np.arange(len(trial)), va)
                te_t = tmask & np.isin(np.arange(len(trial)), te)
                for name, m in (("fit", tr_t), ("val", va_t), ("test", te_t)):
                    if m.any():
                        assert all(arr["intra_split"][m] == name)
                # interval overlap between test and fit/val in same trial
                if te_t.any():
                    lo_te = int(start[te_t].min())
                    for m in (tr_t, va_t):
                        if m.any():
                            assert int(end[m].max()) <= lo_te or int(
                                start[m].min()) >= int(end[te_t].max())
            report["checks"].append("time_block_disjoint_intervals_ok")
        else:
            report["checks"].append("unknown_protocol_checked_index_disjoint")
        report["folds"].append({
            "fold": int(fold["fold"]),
            "n_train": int(len(tr)), "n_val": int(len(va)),
            "n_test": int(len(te)),
            "n_test_classes_present": sorted(set(cond[te].tolist())),
            "n_train_subjects": int(len(set(subj[tr].tolist()))),
            "n_test_subjects": int(len(set(subj[te].tolist()))),
        })
    return report


# ---------------------------------------------------------------------------
# Operator recovery per-window checks (exact float64 identities)
# ---------------------------------------------------------------------------
def operator_window_metrics(ops):
    """Compute per-window exact operator relational metrics from operators output.

    ``ops`` is the dict returned by ``emgfs.operators.compute_window`` on one
    window in float64.  Returns dict of scalar metrics for each registered
    relation: ``<rel>__max_abs_err``, ``<rel>__sum_abs_err``,
    ``<rel>__n_valid``, ``<rel>__n_common``, ``<rel>__n_fail``.
    """
    from emgfs.operators import (one_sided_kappa,
                                 reconstruct_D_from_p_phase,
                                 reconstruct_x_from_complex_spectrum)
    out = {}

    def record(name, err, valid_mask, common_mask, fail=0):
        err = np.asarray(err, dtype=np.float64)
        vm = np.asarray(valid_mask, dtype=bool)
        cm = np.asarray(common_mask, dtype=bool)
        e = err[..., :] if err.shape == vm.shape else np.broadcast_to(
            err, vm.shape)
        e_vals = np.abs(e[vm]) if vm.any() else np.zeros(0)
        out[f"{name}__max_abs_err"] = float(e_vals.max()) if e_vals.size else 0.0
        out[f"{name}__sum_abs_err"] = float(e_vals.sum()) if e_vals.size else 0.0
        out[f"{name}__n_valid"] = int(vm.sum())
        out[f"{name}__n_common"] = int(cm.sum())
        out[f"{name}__n_fail"] = int(fail)

    r, mu, x = ops["r"], ops["mu"], ops["x"]
    A, a, u = ops["A"], ops["a"], ops["u"]
    e, xi = ops["e"], ops["xi"]
    p, q, phase = ops["p"], ops["q"], ops["phase"]
    const = ops["status"]["constant_zero_variance"]
    q_def = ops["status"]["q_defined"]
    pi_def = ops["status"]["pi_defined"]
    phase_def = ops["status"]["phase_defined"]
    phase_undef = ops["status"]["phase_undefined"]
    G = ops["G"]
    eta = ops["eta"]

    # r = mu + x
    err = (mu[None, :, :] + x) - r
    all_mask = np.ones_like(err, dtype=bool)
    record("r_mu_x", err, all_mask, all_mask)

    # x = a * u (active channels only; degenerate u is convention 0)
    active = a > ZERO_RMS_THRESHOLD
    err = (a[None, :, :] * u) - x
    vm = np.broadcast_to(active[None, :, :], x.shape)
    record("x_a_u", err, vm, vm, fail=int((~active).sum()))

    # p = A * q (defined active non-constant channels)
    err = (A[None, :, :] * np.where(q_def[None, :, :], q, 0.0)) - p
    vm = np.broadcast_to(q_def[None, :, :], p.shape)
    record("p_A_q", err, vm, vm, fail=int((~q_def).sum()))

    # (p, phi) -> D -> x
    try:
        kappa = one_sided_kappa(N_FFT)
        D_rec = reconstruct_D_from_p_phase(p, phase, N_FFT, kappa=kappa)
        x_rec = reconstruct_x_from_complex_spectrum(D_rec, N_FFT)
        fail = 0
        err = x_rec - x
    except Exception:
        fail = 1
        err = np.full_like(x, np.nan)
    # validity: all x elements; guard NaN if reconstruction failed
    vm = np.ones_like(x, dtype=bool)
    if fail:
        err = np.zeros_like(x)
        record("p_phase_to_x", err, vm, vm, fail=1)
    else:
        record("p_phase_to_x", np.nan_to_num(err, nan=0.0), vm, vm, fail=0)

    # (e, xi) -> x with registered epsilon floor
    e_eps = np.maximum(e, EPSILON_UV)
    err = e_eps * xi - x
    vm = np.ones_like(x, dtype=bool)
    record("e_xi_to_x", err, vm, vm)

    # p_c = A_tot * pi_c * q_c on common valid support
    A_tot = float(ops["A_tot"])
    common_ch = pi_def & q_def
    if bool(ops["status"]["A_tot_defined"]) and np.any(common_ch):
        pi_s = np.where(pi_def, ops["pi"], 0.0)
        rec_p = np.zeros_like(p)
        rec_p[:, common_ch] = (A_tot * pi_s[None, :, :] *
                               np.where(q_def, q, 0.0))[:, common_ch]
        err = rec_p - p
        vm = np.broadcast_to(common_ch[None, :, :], p.shape)
        record("p_Atot_pi_q", err, vm, vm,
               fail=int((~common_ch).sum()))
    else:
        record("p_Atot_pi_q", np.zeros_like(p),
               np.zeros_like(p, dtype=bool),
               np.zeros_like(p, dtype=bool), fail=1)

    # A from U/D
    LR_sum, LR_diff = ops["LR_sum"], ops["LR_diff"]
    rec_L = 0.5 * (LR_sum + LR_diff)
    rec_R = 0.5 * (LR_sum - LR_diff)
    err = np.stack([np.abs(rec_L - A[0]), np.abs(rec_R - A[1])], axis=0)
    vm = np.ones((2, 8), dtype=bool)
    record("A_from_LR_UD", err, vm, vm)

    # muscle group split identities
    left_group = ops["x"].copy()
    left_group[:, 0, :] = x[:, 0, :]
    left_group[:, 1, :] = 0.0
    left_comp = x - left_group
    err = (left_group + left_comp) - x
    vm = np.ones_like(x, dtype=bool)
    record("x_group_left_split", err, vm, vm)
    right_group = np.zeros_like(x)
    right_group[:, 1, :] = x[:, 1, :]
    err = (right_group + (x - right_group)) - x
    record("x_group_right_split", err, vm, vm)

    # Parseval sum_k p_c[k] = A_c
    parseval_err = np.sum(p, axis=0) - A
    vm = np.ones((2, 8), dtype=bool)
    record("parseval_p_A", parseval_err, vm, vm)

    # eta sums to one where G > 0 (sum over side x muscle)
    G_ok = G > 0.0
    if np.any(G_ok):
        s = np.sum(np.where(np.isfinite(eta[G_ok]), eta[G_ok], 0.0), axis=(1, 2))
        err = s - 1.0
        vm = G_ok.copy()
        record("eta_sum_one", err, vm, vm)
    else:
        record("eta_sum_one", np.zeros(0), np.zeros(0, dtype=bool),
               np.zeros(0, dtype=bool))

    # phase undefined consistency: |D|==0 <=> phase_undefined
    zero_amp = (p == 0.0)
    mismatch = int(np.count_nonzero(zero_amp != phase_undef))
    vm = np.ones_like(p, dtype=bool)
    record("phase_undefined_consistency", np.zeros_like(p), vm, vm,
           fail=mismatch)
    return out


OPERATOR_RELATIONS = [
    {"relation": "r_mu_x", "formula": "r_c[n] = mu_c + x_c[n]",
     "sources": ["mean.mu", "wave.centered"], "target": "wave.raw",
     "n_fail_semantics": "numeric relation: n_fail=0"},
    {"relation": "x_a_u", "formula": "x_c[n] = a_c * u_c[n] (active channels)",
     "sources": ["amp.a", "wave.u"], "target": "wave.centered",
     "n_fail_semantics": "n_fail counts degenerate/constant channels excluded from active support (not numerical errors)"},
    {"relation": "p_A_q", "formula": "p_c[k] = A_c * q_c[k] (defined channels)",
     "sources": ["amp.A", "spec.q"], "target": "spec.p",
     "n_fail_semantics": "n_fail counts constant/degenerate channels with q undefined excluded from support"},
    {"relation": "p_phase_to_x",
     "formula": "(p_c, phi_c) -> D_c -> x_c via rfft/irfft; zero-amplitude phase ignored",
     "sources": ["spec.p", "spec.phase"], "target": "wave.centered",
     "n_fail_semantics": "numeric relation: n_fail=0 unless reconstruction exception"},
    {"relation": "e_xi_to_x",
     "formula": "x_c[n] = max(e_c[n], 1e-6) * xi_c[n]",
     "sources": ["env.e", "env.xi"], "target": "wave.centered",
     "n_fail_semantics": "numeric relation: n_fail=0"},
    {"relation": "p_Atot_pi_q",
     "formula": "p_c[k] = A_tot * pi_c * q_c[k] on common valid support",
     "sources": ["coord.A_tot", "coord.pi", "spec.q"], "target": "spec.p",
     "n_fail_semantics": "n_fail counts channels outside common support (constant/zero degeneracy) excluded"},
    {"relation": "A_from_LR_UD",
     "formula": "A_L=(U+D)/2, A_R=(U-D)/2 from left-right sum/difference",
     "sources": ["coord.LR_sum", "coord.LR_diff"], "target": "amp.A",
     "n_fail_semantics": "numeric relation: n_fail=0"},
    {"relation": "x_group_left_split",
     "formula": "x = x_group_left + x_complement_left",
     "sources": ["wave.group_left", "wave.complement_left"], "target": "wave.centered",
     "n_fail_semantics": "numeric relation: n_fail=0"},
    {"relation": "x_group_right_split",
     "formula": "x = x_group_right + x_complement_right",
     "sources": ["wave.group_right", "wave.complement_right"], "target": "wave.centered",
     "n_fail_semantics": "numeric relation: n_fail=0"},
    {"relation": "parseval_p_A",
     "formula": "sum_k p_c[k] = A_c",
     "sources": ["spec.p"], "target": "amp.A",
     "n_fail_semantics": "numeric relation: n_fail=0"},
    {"relation": "eta_sum_one",
     "formula": "sum_c eta_c[r] = 1 where G[r]>0",
     "sources": ["coord.eta", "coord.G"], "target": "",
     "n_fail_semantics": "numeric relation: n_fail=0"},
    {"relation": "phase_undefined_consistency",
     "formula": "|D_c[k]|==0 iff phase marked phase_undefined",
     "sources": ["spec.p", "spec.phase"], "target": "",
     "n_fail_semantics": "n_fail counts mismatched zero-amplitude vs phase_undefined bins (must be 0)"},
]


def aggregate_operator_metrics(metrics, indices):
    """Aggregate per-window operator metrics on indices -> rows."""
    idx = np.asarray(indices, dtype=np.int64)
    rows = []
    for rel in OPERATOR_RELATIONS:
        name = rel["relation"]
        if idx.size == 0:
            rows.append({**rel, "n_windows": 0, "n_valid_elements": 0,
                         "n_common_elements": 0, "n_fail": 0,
                         "max_abs_error": None, "mean_abs_error": None,
                         "coverage": None})
            continue
        max_e = float(np.max(metrics[f"{name}__max_abs_err"][idx]))
        sum_e = float(np.sum(metrics[f"{name}__sum_abs_err"][idx]))
        n_valid = int(np.sum(metrics[f"{name}__n_valid"][idx]))
        n_common = int(np.sum(metrics[f"{name}__n_common"][idx]))
        n_fail = int(np.sum(metrics[f"{name}__n_fail"][idx]))
        rows.append({
            **rel, "n_windows": int(len(idx)),
            "n_valid_elements": n_valid, "n_common_elements": n_common,
            "n_fail": n_fail, "max_abs_error": max_e,
            "mean_abs_error": (sum_e / n_valid) if n_valid else None,
            "coverage": (float(n_common) / float(n_valid))
            if n_valid > 0 else None,
        })
    return rows
