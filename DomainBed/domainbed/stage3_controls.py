"""Stage-3 unified-treatment control group for complete-sequence HAR.

Order per complete native instance (frozen task card, fixed T*=1024):
  complete native sequence -> physical operators on native time axis
  -> optional treatment on native object -> same-rule length adaptation
  -> structure-matched self-reconstruction encoder (frozen primary setting;
     optional end-to-end setting) -> fusion -> DomainBed DG algorithm
     (ERM, DANN, CORAL, IRM, GroupDRO).

The DomainBed algorithms are invoked through their original classes and
``update()`` implementations; only a model-layer featurizer is selected via
hparams in ``networks.Featurizer``.  Split/cache binding, task-version and
task-card hashes are reused from ``tactile_sequence_splits``/``_data``.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter, OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from domainbed import tactile_sequence_baseline as BL
from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_sequence_component_eval as EV
from domainbed import tactile_sequence_components as SC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_relative_reference as RR
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_treatments as TT

STAGE3_SCHEMA = "tactile_sequence_stage3_controls/v1"
STAGE3_CHECKPOINT_SCHEMA = "tactile_sequence_stage3_checkpoint/v1"
STAGE3_ALGORITHMS = ("ERM", "DANN", "CORAL", "IRM", "GroupDRO")
STAGE3_SCHEMES = (
    "full_field_raw",
    "full_field_treated",
    "component_raw",
    "component_unified",
    "component_pi",
)
DEFAULT_COMPONENTS_15 = list(SC.REPRESENTATIVE_COMPONENTS)
# dist.relative/dist.cop are unusable after the frozen adaptation rule on
# UnderPressure (incomplete native validity on all instances) and on most
# Self instances; they are excluded from the default joint component set
# rather than imputed.  All 15 remain available via --component_set
# representative_15 or --components.
DEFAULT_COMPONENTS_13 = [
    c for c in DEFAULT_COMPONENTS_15
    if c not in ("dist.relative", "dist.cop")
]
DEFAULT_SCHEMES = [
    "full_field_raw", "full_field_treated", "component_raw",
    "component_unified",
]
DEFAULT_ENCODER_MODE = "frozen"
DEFAULT_FUSION_HIDDEN = 64
DEFAULT_FEATURE_DIM = 64
ALLOWED_CUDA_DEVICES_DEFAULT = "4,5,6,7"


def safe_id(s):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_"
                   for ch in str(s))


def _write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = list(fieldnames or rows[0].keys())
    seen = set(fields)
    if fieldnames is None:
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    fields.append(k)
                    seen.add(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def _stable_hash(obj):
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _code_provenance():
    mod_dir = os.path.dirname(os.path.abspath(__file__))
    files = {}
    for name in ("algorithms.py", "networks.py", "hparams_registry.py",
                 "stage3_controls.py"):
        p = os.path.join(mod_dir, name)
        files[name] = SD.sha256_file(p) if os.path.exists(p) else None
    return {
        "domainbed_module_dir": mod_dir,
        "file_sha256": files,
        "algorithms_md5_unused": None,
        "algorithms_sha256": files.get("algorithms.py"),
        "networks_sha256": files.get("networks.py"),
        "hparams_registry_sha256": files.get("hparams_registry.py"),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "algorithm_formula_modified": False,
        "featurizer_adapter_location": "networks.Featurizer -> "
                                       "stage3_controls.build_stage3_featurizer",
    }


# ---------------------------------------------------------------------------
# Treatment planning / scheme definitions / reference helpers
# ---------------------------------------------------------------------------
def planned_treatments(cid):
    props = TT.component_properties(cid)
    plan = ["N0"]
    if props.get("zscore_mode") not in (None, "spatial_field_metadata"):
        plan.append("N_z")
    if props.get("region_mode") is not None:
        plan.append("N_H")
    if props.get("share_mode") is not None:
        plan.append("N_L")
    if props.get("static_total"):
        plan.append("N_static_total")
    if props.get("amplitude_degree") is not None:
        plan.append("N_s")
    if props.get("static_baseline_mode") is not None:
        plan.append("N_B")
    return list(OrderedDict.fromkeys(plan))


def reference_modes_for(cid, tid):
    if tid in ("N_s", "N_B"):
        return ["in_sample_control"]
    return ["not_applicable"]


def compact_reference_record(entry):
    if entry is None:
        return {
            "reference_selection_status": "not_queried",
            "reference_missing_reference": None,
            "reference_missing_reason": None,
            "reference_array_key": None,
            "reference_frame_start": None,
            "reference_frame_end": None,
            "reference_s_n": None,
            "reference_B_present": None,
            "reference_V_B_present": None,
            "reference_protocol": None,
            "reference_content_verification_ok": None,
            "reference_independent_of_instance": False,
            "reference_formal_independent_static_reference": False,
        }
    sel = RR.entry_to_selection_record(entry)
    status = entry.get("status")
    return {
        "reference_selection_status": status,
        "reference_missing_reference": bool(status == "missing_reference"),
        "reference_missing_reason": entry.get("missing_reason"),
        "reference_array_key": entry.get("array_key"),
        "reference_frame_start": entry.get("frame_start"),
        "reference_frame_end": entry.get("frame_end"),
        "reference_time_start_s": entry.get("time_start_s"),
        "reference_time_end_s": entry.get("time_end_s"),
        "reference_s_n": entry.get("s_n"),
        "reference_B_present": bool(entry.get("B") is not None),
        "reference_V_B_present": bool(entry.get("V_B") is not None),
        "reference_protocol": entry.get("reference_protocol"),
        "reference_content_verification_ok": bool(sel.get("verification_ok")),
        "reference_independent_of_instance": False,
        "reference_formal_independent_static_reference": False,
        "reference_b_k_generated": False,
    }


def resolve_schemes(requested_schemes, components, full_field_treatment,
                    component_unified_treatment, pi_mapping=None):
    """Build runtime scheme configs for the requested Stage-3 schemes."""
    requested = list(OrderedDict.fromkeys(
        [str(x).strip() for x in requested_schemes]))
    for sid in requested:
        if sid not in STAGE3_SCHEMES:
            raise ValueError(f"Unknown Stage-3 scheme {sid!r}; known: "
                             f"{list(STAGE3_SCHEMES)}")
    components = list(OrderedDict.fromkeys([str(c) for c in components]))
    allowed_components = set(SC.REPRESENTATIVE_COMPONENTS)
    unknown = [c for c in components if c not in allowed_components]
    if unknown:
        raise ValueError(f"Unknown representative components: {unknown}")
    if not components:
        raise ValueError("component scheme requires at least one component")
    full_tid = TT.normalize_treatment_id(full_field_treatment)
    comp_tid = TT.normalize_treatment_id(component_unified_treatment)
    pi_map_norm = None
    if pi_mapping is not None:
        pi_map_norm = {}
        for k, v in dict(pi_mapping).items():
            if str(k) not in components:
                raise ValueError(f"pi_mapping key {k!r} not in components")
            pi_map_norm[str(k)] = TT.normalize_treatment_id(v)
    specs = []
    for sid in requested:
        if sid == "full_field_raw":
            specs.append({
                "scheme_id": sid,
                "family": "full_field",
                "branches": ["field.full"],
                "requested_treatment": "N0",
                "branch_treatment_map": {"field.full": "N0"},
                "branch_nonapplicable_identity_retained": {},
                "configured": True,
                "description": "full field raw (field.full + N0 identity)",
                "decision_rule": "fixed_identity_control",
                "pi_mapping": None,
            })
        elif sid == "full_field_treated":
            specs.append({
                "scheme_id": sid,
                "family": "full_field",
                "branches": ["field.full"],
                "requested_treatment": full_tid,
                "branch_treatment_map": {"field.full": full_tid},
                "branch_nonapplicable_identity_retained": {},
                "configured": True,
                "description": f"full field overall treatment {full_tid}",
                "decision_rule": "uniform_treatment_on_complete_field",
                "pi_mapping": None,
            })
        elif sid == "component_raw":
            specs.append({
                "scheme_id": sid,
                "family": "component",
                "branches": list(components),
                "requested_treatment": "N0",
                "branch_treatment_map": {c: "N0" for c in components},
                "branch_nonapplicable_identity_retained": {},
                "configured": True,
                "description": "components raw (identical component branches, "
                               "all identity, encode then fuse)",
                "decision_rule": "fixed_identity_control",
                "pi_mapping": None,
            })
        elif sid == "component_unified":
            bmap = {}
            nonapp = {}
            for c in components:
                applicable = comp_tid == "N0" or \
                    comp_tid in planned_treatments(c)
                if applicable:
                    bmap[c] = comp_tid
                    nonapp[c] = False
                else:
                    bmap[c] = "N0"
                    nonapp[c] = True
            specs.append({
                "scheme_id": sid,
                "family": "component",
                "branches": list(components),
                "requested_treatment": comp_tid,
                "branch_treatment_map": bmap,
                "branch_nonapplicable_identity_retained": nonapp,
                "configured": True,
                "description": f"components + unified applicable treatment "
                               f"{comp_tid}; branches where not applicable "
                               f"retain identity with explicit N/A status",
                "decision_rule": "uniform_applicable_treatment_across_"
                                 "component_branches",
                "pi_mapping": None,
            })
        else:  # component_pi
            if pi_map_norm is None:
                specs.append({
                    "scheme_id": sid,
                    "family": "component",
                    "branches": list(components),
                    "requested_treatment": "pi",
                    "branch_treatment_map": None,
                    "branch_nonapplicable_identity_retained": None,
                    "configured": False,
                    "status": "reserved_not_configured",
                    "description": "per-component treatment rule pi "
                                   "(reserved interface; requires "
                                   "--pi_mapping JSON)",
                    "decision_rule": "mechanism_or_stage2_pi_mapping",
                    "pi_mapping": None,
                })
            else:
                bmap = {}
                nonapp = {}
                for c in components:
                    tid = pi_map_norm.get(c, "N0")
                    applicable = tid == "N0" or tid in planned_treatments(c)
                    bmap[c] = tid if applicable else "N0"
                    nonapp[c] = bool(not applicable)
                specs.append({
                    "scheme_id": sid,
                    "family": "component",
                    "branches": list(components),
                    "requested_treatment": "pi",
                    "branch_treatment_map": bmap,
                    "branch_nonapplicable_identity_retained": nonapp,
                    "configured": True,
                    "description": "per-component treatment rule pi from "
                                   "explicit mapping",
                    "decision_rule": "explicit_pi_mapping_not_auto_searched",
                    "pi_mapping": {c: bmap[c] for c in components},
                })
    return specs


# ---------------------------------------------------------------------------
# Branch encoder-only modules (same encode path as component autoencoders)
# ---------------------------------------------------------------------------
def _group_norm(channels, max_groups=8):
    channels = int(channels)
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class SpatioTemporalEncoderOnly(nn.Module):
    def __init__(self, input_shape, latent_dim=8, spatial_hidden=4,
                 temporal_hidden=8, temporal_hidden2=16, spatial_pool=2,
                 temporal_kernel1=9, temporal_kernel2=5,
                 temporal_stride1=4, temporal_stride2=2, **kwargs):
        super().__init__()
        T, C, H, W = [int(x) for x in input_shape]
        self.input_shape = (T, C, H, W)
        self.T, self.C, self.H, self.W = T, C, H, W
        self.latent_dim = int(latent_dim)
        ph = max(1, min(int(spatial_pool), H))
        pw = max(1, min(int(spatial_pool), W))
        self.spatial = nn.Sequential(
            nn.Conv2d(C, spatial_hidden, kernel_size=3, padding=1),
            _group_norm(spatial_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(spatial_hidden, spatial_hidden, kernel_size=3,
                      padding=1),
            _group_norm(spatial_hidden),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((ph, pw)),
        )
        sp_dim = int(spatial_hidden) * ph * pw
        self.spatial_proj = nn.Linear(sp_dim, int(temporal_hidden))
        self.temporal = nn.Sequential(
            nn.Conv1d(temporal_hidden, temporal_hidden,
                      kernel_size=int(temporal_kernel1),
                      stride=int(temporal_stride1),
                      padding=int(temporal_kernel1) // 2),
            _group_norm(temporal_hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(temporal_hidden, temporal_hidden2,
                      kernel_size=int(temporal_kernel2),
                      stride=int(temporal_stride2),
                      padding=int(temporal_kernel2) // 2),
            _group_norm(temporal_hidden2),
            nn.ReLU(inplace=True),
        )
        self.to_latent = nn.Linear(int(temporal_hidden2) * 2,
                                   int(latent_dim))
        self.n_outputs = self.latent_dim

    def encode(self, x):
        B = x.shape[0]
        frames = x.reshape(B * self.T, self.C, self.H, self.W)
        s = self.spatial(frames).reshape(B, self.T, -1)
        s = self.spatial_proj(s)
        t = s.transpose(1, 2)
        t = self.temporal(t)
        pooled = torch.cat([t.mean(dim=-1), t.amax(dim=-1)], dim=1)
        return self.to_latent(pooled)

    def forward(self, x):
        return self.encode(x)


class TimeCurveEncoderOnly(nn.Module):
    def __init__(self, input_shape, latent_dim=8, temporal_hidden=8,
                 temporal_hidden2=16, temporal_kernel1=9,
                 temporal_kernel2=5, temporal_stride1=4,
                 temporal_stride2=2, **kwargs):
        super().__init__()
        shape = tuple(int(x) for x in input_shape)
        self.input_shape = shape
        self.T = shape[0]
        self.channels = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        self.hidden = int(temporal_hidden)
        self.hidden2 = int(temporal_hidden2)
        self.latent_dim = int(latent_dim)
        self.temporal = nn.Sequential(
            nn.Conv1d(self.channels, temporal_hidden,
                      kernel_size=int(temporal_kernel1),
                      stride=int(temporal_stride1),
                      padding=int(temporal_kernel1) // 2),
            _group_norm(temporal_hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(temporal_hidden, temporal_hidden2,
                      kernel_size=int(temporal_kernel2),
                      stride=int(temporal_stride2),
                      padding=int(temporal_kernel2) // 2),
            _group_norm(temporal_hidden2),
            nn.ReLU(inplace=True),
        )
        self.to_latent = nn.Linear(int(temporal_hidden2) * 2,
                                   int(latent_dim))
        self.n_outputs = self.latent_dim

    def encode(self, x):
        B = x.shape[0]
        xf = x.reshape(B, self.T, self.channels).transpose(1, 2)
        t = self.temporal(xf)
        pooled = torch.cat([t.mean(dim=-1), t.amax(dim=-1)], dim=1)
        return self.to_latent(pooled)

    def forward(self, x):
        return self.encode(x)


class StaticFieldEncoderOnly(nn.Module):
    def __init__(self, input_shape, latent_dim=8, static_hidden=8,
                 spatial_pool=2, **kwargs):
        super().__init__()
        shape = tuple(int(x) for x in input_shape)
        if len(shape) != 3:
            raise ValueError(f"StaticFieldEncoderOnly expects [C,H,W], "
                             f"got {shape}")
        C, H, W = shape
        self.input_shape = shape
        self.C, self.H, self.W = C, H, W
        self.latent_dim = int(latent_dim)
        ph = max(1, min(int(spatial_pool), H))
        pw = max(1, min(int(spatial_pool), W))
        self.pool_shape = (ph, pw)
        self.encoder = nn.Sequential(
            nn.Conv2d(C, static_hidden, kernel_size=3, padding=1),
            _group_norm(static_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(static_hidden, static_hidden, kernel_size=3,
                      padding=1),
            _group_norm(static_hidden),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((ph, pw)),
        )
        flat = int(static_hidden) * ph * pw
        self.to_latent = nn.Linear(flat, int(latent_dim))
        self.n_outputs = self.latent_dim

    def encode(self, x):
        return self.to_latent(self.encoder(x).flatten(1))

    def forward(self, x):
        return self.encode(x)


class LowDimIdentityEncoderOnly(nn.Module):
    def __init__(self, input_shape, **kwargs):
        super().__init__()
        shape = tuple(int(x) for x in input_shape)
        self.input_shape = shape
        self.latent_dim = int(np.prod(shape)) if shape else 1
        self.n_outputs = self.latent_dim

    def encode(self, x):
        return x.reshape(x.shape[0], -1).float()

    def forward(self, x):
        return self.encode(x)


class LowDimMLPEncoderOnly(nn.Module):
    def __init__(self, input_shape, latent_dim=8,
                 lowdim_mlp_hidden=16, **kwargs):
        super().__init__()
        shape = tuple(int(x) for x in input_shape)
        self.input_shape = shape
        self.dim = int(np.prod(shape)) if shape else 1
        self.latent_dim = int(latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.dim, int(lowdim_mlp_hidden)),
            nn.ReLU(inplace=True),
            nn.Linear(int(lowdim_mlp_hidden), self.latent_dim),
        )
        self.n_outputs = self.latent_dim

    def encode(self, x):
        return self.encoder(x.reshape(x.shape[0], -1))

    def forward(self, x):
        return self.encode(x)


def build_encoder_only(template_info, encoder_config=None):
    cfg = ENC.merge_encoder_config(encoder_config)
    template = str(template_info["template"])
    shape = [int(x) for x in template_info["input_shape"]]
    if template == "SpatioTemporalEncoder":
        return SpatioTemporalEncoderOnly(shape, **cfg)
    if template == "TimeCurveEncoder":
        return TimeCurveEncoderOnly(shape, **cfg)
    if template == "StaticFieldEncoder":
        return StaticFieldEncoderOnly(shape, **cfg)
    if template == "LowDimEncoder":
        if str(cfg.get("lowdim_mode", "identity_retain")) == \
                "identity_retain":
            return LowDimIdentityEncoderOnly(shape, **cfg)
        return LowDimMLPEncoderOnly(shape, **cfg)
    raise ValueError(f"Unknown encoder template {template!r}")


class FrozenBranchEncoder(nn.Module):
    """Frozen branch encoder with source-train input standardization."""

    def __init__(self, template_info, encoder_config=None,
                 input_mean=0.0, input_std=1.0, latent_dim=None,
                 module=None):
        super().__init__()
        self.template_info = dict(template_info)
        self.encoder_config = ENC.merge_encoder_config(encoder_config)
        self.template = str(template_info["template"])
        self.input_shape = tuple(int(x) for x in template_info["input_shape"])
        self.is_binary = bool(template_info.get("is_binary", False))
        self.identity_retain = bool(
            self.template == "LowDimEncoder" and
            str(self.encoder_config.get("lowdim_mode",
                                        "identity_retain")) ==
            "identity_retain")
        if module is None:
            module = build_encoder_only(template_info, self.encoder_config)
        self.module = module
        self.latent_dim = int(latent_dim if latent_dim is not None
                              else module.n_outputs)
        self.register_buffer("input_mean_buf",
                             torch.tensor([float(input_mean)],
                                          dtype=torch.float32))
        self.register_buffer("input_std_buf",
                             torch.tensor([float(input_std)
                                           if float(input_std) > 1e-12
                                           else 1.0], dtype=torch.float32))
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)

    def encode_tensor(self, x):
        if x.ndim != 1 + len(self.input_shape):
            raise ValueError(
                f"branch input shape {tuple(x.shape)} incompatible with "
                f"input_shape {self.input_shape}")
        if self.identity_retain:
            return self.module.encode(x.float())
        z = (x.float() - self.input_mean_buf) / self.input_std_buf
        return self.module.encode(z)

    def forward(self, x):
        return self.encode_tensor(x)

    def encode_numpy_arrays(self, arrays, batch_size=16):
        arr = _stack_branch_arrays(arrays, self.input_shape)
        n = int(arr.shape[0])
        if n == 0:
            return np.zeros((0, self.latent_dim), dtype=np.float32)
        device = self.input_mean_buf.device
        zs = []
        self.eval()
        bs = max(1, int(batch_size))
        with torch.no_grad():
            for s in range(0, n, bs):
                xb = torch.as_tensor(arr[s:s + bs], dtype=torch.float32,
                                     device=device)
                z = self.encode_tensor(xb)
                zs.append(z.detach().cpu().numpy())
        return np.concatenate(zs, axis=0).astype(np.float32)


def _stack_branch_arrays(arrays, input_shape):
    input_shape = tuple(int(x) for x in input_shape)
    if isinstance(arrays, np.ndarray):
        arr = np.asarray(arrays)
        if arr.ndim == len(input_shape):
            arr = arr[None]
        if tuple(arr.shape[1:]) != input_shape:
            raise ValueError(
                f"array shape {arr.shape} incompatible with input_shape "
                f"{input_shape}")
        return arr.astype(np.float32, copy=False)
    if isinstance(arrays, torch.Tensor):
        arr = arrays.detach().cpu().numpy()
        if arr.ndim == len(input_shape):
            arr = arr[None]
        if tuple(arr.shape[1:]) != input_shape:
            raise ValueError(
                f"tensor shape {arr.shape} != input_shape {input_shape}")
        return arr.astype(np.float32, copy=False)
    if not arrays:
        raise ValueError("empty array list")
    out = []
    for a in arrays:
        aa = np.asarray(a, dtype=np.float32)
        if tuple(aa.shape) != input_shape:
            raise ValueError(
                f"array shape {tuple(aa.shape)} != input_shape "
                f"{input_shape}")
        out.append(aa)
    return np.stack(out, axis=0)


def frozen_branch_from_fitter(fitter):
    module = build_encoder_only(fitter.template_info, fitter.config)
    if fitter.model is not None:
        sd = fitter.model.state_dict()
        enc_keys = list(module.state_dict().keys())
        missing = [k for k in enc_keys if k not in sd]
        if missing:
            raise ValueError(
                f"trained encoder state missing keys: {missing[:5]}")
        module.load_state_dict({k: sd[k] for k in enc_keys}, strict=True)
    br = FrozenBranchEncoder(
        fitter.template_info, fitter.config,
        input_mean=fitter.input_mean, input_std=fitter.input_std,
        latent_dim=fitter.latent_dim, module=module)
    return br


# ---------------------------------------------------------------------------
# Stage-3 featurizers used inside the unmodified DomainBed algorithms
# ---------------------------------------------------------------------------
class Stage3FusionMLP(nn.Module):
    def __init__(self, input_dim, fusion_hidden=64, feature_dim=64,
                 dropout=0.0):
        super().__init__()
        layers = [nn.Linear(int(input_dim), int(fusion_hidden)),
                  nn.ReLU(inplace=True)]
        if float(dropout) > 0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(int(fusion_hidden), int(feature_dim)))
        self.net = nn.Sequential(*layers)
        self.input_dim = int(input_dim)
        self.fusion_hidden = int(fusion_hidden)
        self.feature_dim = int(feature_dim)
        self.n_outputs = self.feature_dim

    def forward(self, x):
        return self.net(x)


class Stage3FusionFeaturizer(nn.Module):
    """Frozen-encoder mode: trainable fusion over frozen branch embeddings."""

    def __init__(self, input_dim, fusion_hidden=64, feature_dim=64,
                 dropout=0.0, **_):
        super().__init__()
        self.mlp = Stage3FusionMLP(input_dim, fusion_hidden, feature_dim,
                                   dropout)
        self.input_dim = int(input_dim)
        self.fusion_hidden = int(fusion_hidden)
        self.feature_dim = int(feature_dim)
        self.dropout_p = float(dropout)
        self.n_outputs = self.feature_dim

    def forward(self, x):
        if x.ndim != 2 or int(x.shape[1]) != self.input_dim:
            raise ValueError(
                f"frozen fusion input shape {tuple(x.shape)} expected "
                f"[B,{self.input_dim}]")
        return self.mlp(x)

    def config(self):
        return {
            "mode": "frozen_fusion",
            "input_dim": self.input_dim,
            "fusion_hidden": self.fusion_hidden,
            "feature_dim": self.feature_dim,
            "dropout": self.dropout_p,
        }


class Stage3EndToEndFeaturizer(nn.Module):
    """End-to-end mode: trainable branch encoders + fusion inside algorithm."""

    def __init__(self, config):
        super().__init__()
        self.config_dict = copy.deepcopy(dict(config))
        branch_cfgs = list(self.config_dict["branches"])
        self.branches = nn.ModuleList()
        self.branch_specs = []
        offset = 0
        total_latent = 0
        for i, br in enumerate(branch_cfgs):
            ti = dict(br["template_info"])
            enc_cfg = ENC.merge_encoder_config(br.get("encoder_config"))
            module = build_encoder_only(ti, enc_cfg)
            self.branches.append(module)
            shape = tuple(int(x) for x in ti["input_shape"])
            width = int(np.prod(shape)) if shape else 1
            identity = bool(module.__class__ is LowDimIdentityEncoderOnly)
            self.register_buffer(
                f"input_mean_{i}",
                torch.tensor([float(br.get("input_mean", 0.0))],
                             dtype=torch.float32))
            self.register_buffer(
                f"input_std_{i}",
                torch.tensor([float(br.get("input_std", 1.0))
                              if float(br.get("input_std", 1.0)) > 1e-12
                              else 1.0], dtype=torch.float32))
            self.branch_specs.append({
                "component_id": br["component_id"],
                "template": ti["template"],
                "input_shape": shape,
                "width": width,
                "offset": offset,
                "identity_retain": identity,
                "latent_dim": int(module.n_outputs),
            })
            offset += width
            total_latent += int(module.n_outputs)
        self.total_width = int(offset)
        self.total_latent = int(total_latent)
        self.mlp = Stage3FusionMLP(
            total_latent,
            int(self.config_dict.get("fusion_hidden", 64)),
            int(self.config_dict.get("feature_dim", 64)),
            float(self.config_dict.get("dropout", 0.0)))
        self.input_dim = self.total_width
        self.feature_dim = int(self.config_dict.get("feature_dim", 64))
        self.n_outputs = self.feature_dim

    def encode_branches(self, x):
        B = x.shape[0]
        if int(x.shape[1]) != self.total_width:
            raise ValueError(
                f"packed input width {int(x.shape[1])} != total_width "
                f"{self.total_width}")
        zs = []
        for i, spec in enumerate(self.branch_specs):
            s, e = spec["offset"], spec["offset"] + spec["width"]
            xb = x[:, s:e].reshape(B, *spec["input_shape"]).float()
            if not spec["identity_retain"]:
                mean = getattr(self, f"input_mean_{i}")
                std = getattr(self, f"input_std_{i}")
                xb = (xb - mean) / std
            z = self.branches[i].encode(xb)
            zs.append(z)
        return torch.cat(zs, dim=1)

    def forward(self, x):
        z = self.encode_branches(x)
        return self.mlp(z)

    def config(self):
        return copy.deepcopy(self.config_dict)


def build_stage3_featurizer(config):
    mode = str(config.get("mode"))
    if mode == "frozen_fusion":
        return Stage3FusionFeaturizer(
            int(config["input_dim"]),
            fusion_hidden=int(config.get("fusion_hidden", 64)),
            feature_dim=int(config.get("feature_dim", 64)),
            dropout=float(config.get("dropout", 0.0)))
    if mode == "end_to_end":
        return Stage3EndToEndFeaturizer(config)
    raise ValueError(f"Unknown Stage-3 featurizer mode {mode!r}")


def pack_branch_fusion_input(branch_arrays, branch_order):
    """Pack branch raw adapted arrays into one flat vector per instance."""
    pieces = []
    for cid in branch_order:
        arr = np.asarray(branch_arrays[cid], dtype=np.float32)
        pieces.append(arr.reshape(-1))
    return np.concatenate(pieces, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Split subsetting and per-fold scheme data preparation
# ---------------------------------------------------------------------------
def _select_subset_indices(indices, labels, subjects, max_n, seed=0):
    """Subject-preserving deterministic subset for smoke runs only."""
    indices = [int(i) for i in indices]
    if max_n is None or int(max_n) <= 0 or len(indices) <= int(max_n):
        return list(indices)
    max_n = int(max_n)
    rng = np.random.RandomState(int(seed))
    by_subj = OrderedDict()
    for i in indices:
        s = str(subjects[i])
        by_subj.setdefault(s, []).append(int(i))
    # deterministically mix within subject by label then global index
    subj_orders = OrderedDict()
    for s in sorted(by_subj.keys()):
        by_cls = OrderedDict()
        for i in sorted(by_subj[s], key=lambda x: (int(labels[x]), int(x))):
            by_cls.setdefault(int(labels[i]), []).append(i)
        cyc = []
        pos = 0
        while True:
            added = False
            for c in list(by_cls.keys()):
                if pos < len(by_cls[c]):
                    cyc.append(by_cls[c][pos])
                    added = True
            if not added:
                break
            pos += 1
        subj_orders[s] = cyc
    picked = []
    ptr = {s: 0 for s in subj_orders}
    subjects_sorted = list(subj_orders.keys())
    while len(picked) < max_n:
        added = False
        for s in subjects_sorted:
            if len(picked) >= max_n:
                break
            if ptr[s] < len(subj_orders[s]):
                picked.append(subj_orders[s][ptr[s]])
                ptr[s] += 1
                added = True
        if not added:
            break
    return sorted(picked)


def _reference_contexts(loaded, sensor, rel_entry):
    if rel_entry is not None and str(rel_entry.get("status")) == "available":
        rel_protocol = RR.PROTOCOL_IN_SAMPLE_REL_QS
        rel_ctx = SC.build_treatment_context(
            loaded, sensor, reference=rel_entry.get("reference"),
            reference_protocol=rel_protocol)
    elif rel_entry is not None:
        rel_protocol = RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING
        rel_ctx = SC.build_treatment_context(
            loaded, sensor, reference=rel_entry.get("reference"),
            reference_protocol=rel_protocol)
    else:
        rel_protocol = RR.PROTOCOL_NOT_APPLICABLE
        rel_ctx = SC.build_treatment_context(
            loaded, sensor, reference=None,
            reference_protocol=rel_protocol)
    neutral_ctx = SC.build_treatment_context(
        loaded, sensor, reference=None, reference_protocol=None)
    return neutral_ctx, rel_ctx, rel_protocol


def _region_params_for_instance(sensor, comps, dataset):
    rm = sensor.get("region_masks") if isinstance(sensor, dict) else None
    if rm is not None and np.asarray(rm).ndim == 3:
        rm_arr = np.asarray(rm, dtype=bool)
        nh_mask = rm_arr[-1]
        rnames = sensor.get("region_names") or []
        nh_region_name = (str(rnames[-1]) if len(rnames) == len(rm_arr)
                          else f"region_{len(rm_arr) - 1}")
        source = "sensor_config_region_masks_last_region"
    else:
        ref_key = "field.full" if "field.full" in comps else (
            next(iter(comps.keys())) if comps else None)
        if ref_key is None:
            raise ValueError(f"{dataset}: cannot resolve N_H region mask")
        shape = np.shape(comps[ref_key]["X"])
        H_sp, W_sp = int(shape[-2]), int(shape[-1])
        nh_mask = np.zeros((H_sp, W_sp), dtype=bool)
        nh_mask[:, W_sp // 2:] = True
        nh_region_name = "fixed_last_half_columns"
        source = "fallback_spatial_half_columns"
    return {"region_mask": nh_mask, "region_name": nh_region_name}, \
        nh_region_name, source, int(np.sum(nh_mask))


def _prepare_variant(cid, item, tid, ctx, params, nm, target_T,
                     reference_protocol, shared_split_id):
    spec = item["spec"]
    policy = SC.component_adaptation_policy(cid, spec)
    out = {
        "component_id": cid,
        "treatment_id": tid,
        "status": None,
        "applied": False,
        "reason": None,
        "reference_protocol": reference_protocol,
        "reference_is_formal_independent_static_reference": None,
        "reference_independent_of_instance": None,
        "treatment_formula": None,
        "restoration_formula": None,
        "native_shape": list(np.shape(item["X"])),
        "adaptation_policy": policy,
        "adaptation_status": None,
        "adapted_available": False,
        "fft_used": False,
        "adapted_shape": None,
        "valid_fraction": None,
        "n_valid_elements": None,
        "template_info": None,
        "usable": False,
        "unusable_reason": None,
        "array": None,
        "mask": None,
    }
    try:
        res = SC.apply_sequence_treatment(
            tid, cid, item, ctx, params=params,
            shared_split_id=shared_split_id,
            reference_protocol=reference_protocol)
    except Exception as exc:
        out["status"] = "exception"
        out["reason"] = f"treatment_exception: {exc}"
        out["unusable_reason"] = out["reason"]
        return out
    out.update({
        "status": res.get("status"),
        "applied": bool(res.get("applied")),
        "reason": res.get("reason"),
        "reference_protocol": res.get(
            "reference_protocol", reference_protocol),
        "reference_is_formal_independent_static_reference":
            res.get("reference_is_formal_independent_static_reference"),
        "reference_independent_of_instance":
            res.get("reference_independent_of_instance"),
        "treatment_formula": res.get("formula"),
        "restoration_formula": res.get("restore"),
    })
    if res.get("X_tilde") is None:
        out["unusable_reason"] = (res.get("reason") or
                                  f"treatment_status_{res.get('status')}")
        return out
    try:
        ad = SC.adapt_component_result(
            cid, spec, res["X_tilde"], res["V_tilde"], nm, int(target_T),
            compute_roundtrip=False)
    except Exception as exc:
        out["adaptation_status"] = "exception"
        out["unusable_reason"] = f"adapt_exception: {exc}"
        return out
    out["adaptation_status"] = ad.get("status")
    out["adaptation_policy"] = ad.get("adaptation_policy", policy)
    out["adapted_available"] = bool(ad.get("adapted_available"))
    out["fft_used"] = bool(ad.get("fft_used"))
    out["adapted_shape"] = ad.get("adapted_shape")
    if not out["adapted_available"] or ad.get("X_adapted") is None:
        out["unusable_reason"] = (ad.get("reason") or ad.get("status") or
                                  "adaptation_unavailable")
        return out
    normd = ENC.normalize_adapted_component_data(
        cid, spec, ad.get("adaptation_policy"), ad.get("X_adapted"),
        ad.get("V_adapted"))
    out["template_info"] = normd.get("template_info")
    if not normd.get("usable"):
        out["unusable_reason"] = normd.get("reason") or "encoder_data_unusable"
        return out
    out.update({
        "usable": True,
        "array": normd["array"],
        "mask": normd["mask"],
        "valid_fraction": normd.get("valid_fraction"),
        "n_valid_elements": normd.get("n_valid_elements"),
    })
    return out


def prepare_scheme_entries(cache, spec, fold, sides_indices, schemes,
                           project_root, target_T=SPECS.DEFAULT_TARGET_T,
                           rel_index=None, verbose=True):
    """Compute native components/treatments/adaptation for one fold.

    Returns ``scheme_entries[scheme_id][side] -> list[entry]`` and metadata.
    Only the union of indices in ``sides_indices`` is processed.  Entries for
    each scheme are returned in the order of ``sides_indices[side]``.
    """
    ds = cache.dataset
    instances = spec.get("instances") or []
    if not instances:
        raise ValueError(f"{ds}: split spec missing instance metadata rows")
    gi_to_side = {}
    for side in ("train", "val", "test"):
        for gi in sides_indices.get(side, []):
            gi = int(gi)
            if gi in gi_to_side:
                raise ValueError(f"{ds} fold {fold}: global_index {gi} "
                                 f"appears in multiple split sides")
            gi_to_side[gi] = side
    needed_components = list(OrderedDict.fromkeys(
        [c for sc in schemes if sc.get("configured") for c in sc["branches"]]))
    if not needed_components:
        raise ValueError("No configured schemes with components")
    rec_info = SD.build_instance_records(ds, project_root,
                                         include_excluded=False)
    rec_by_id = {r["instance_id"]: r for r in rec_info["included"]}
    labels_all = np.asarray(cache.meta["y"], dtype=np.int64)
    class_names = [str(c) for c in cache.classes]
    entries_by_scheme = {sc["scheme_id"]: {} for sc in schemes
                         if sc.get("configured")}
    treatment_status_counts = Counter()
    adaptation_status_counts = Counter()
    reference_selection_counts = Counter()
    reference_selections = []
    processed = 0
    t0 = time.time()
    total_instances = len(gi_to_side)
    for gi in sorted(gi_to_side.keys()):
        side = gi_to_side[gi]
        meta_row = instances[gi]
        iid = str(meta_row["instance_id"])
        rec = rec_by_id.get(iid)
        if rec is None:
            raise ValueError(f"{ds}: native record missing for {iid}")
        loaded = SD.load_native_sequence(rec, project_root)
        nm = loaded["meta"]
        comps, ctx_native, sensor, refs = SC.compute_native_components(
            loaded, component_ids=needed_components, dataset=ds,
            project_root=project_root)
        nh_params, nh_region_name, nh_region_source, nh_n = \
            _region_params_for_instance(sensor, comps, ds)
        rel_entry = (rel_index.lookup(ds, iid)
                     if rel_index is not None else None)
        if rel_index is not None:
            reference_selection_counts[str(rel_entry.get("status"))] += 1
            sel = RR.entry_to_selection_record(rel_entry)
            sel["fold"] = int(fold)
            reference_selections.append(sel)
        ref_record = compact_reference_record(rel_entry)
        neutral_ctx, rel_ctx, rel_protocol = _reference_contexts(
            loaded, sensor, rel_entry)
        shared_split_id = str(meta_row.get("split_group", iid))
        subject = str(meta_row.get("subject",
                                   cache.meta["subject"][gi]))
        label = int(labels_all[gi])
        class_name = str(cache.meta["class_name"][gi])
        variant_cache = {}

        def get_variant(cid, tid):
            key = (str(cid), str(tid))
            if key in variant_cache:
                return variant_cache[key]
            params = nh_params if str(tid) == "N_H" else None
            if str(tid) in ("N_s", "N_B"):
                ctx = rel_ctx
                ref_protocol = rel_protocol
            else:
                ctx = neutral_ctx
                ref_protocol = RR.PROTOCOL_NOT_APPLICABLE
            v = _prepare_variant(
                str(cid), comps[str(cid)], str(tid), ctx, params, nm,
                int(target_T), ref_protocol, shared_split_id)
            v["nh_region_name"] = (nh_region_name
                                   if str(tid) == "N_H" else None)
            v["nh_region_mask_n_cells"] = (nh_n
                                           if str(tid) == "N_H" else None)
            v["nh_region_source"] = (nh_region_source
                                     if str(tid) == "N_H" else None)
            variant_cache[key] = v
            return v

        for sc in schemes:
            if not sc.get("configured"):
                continue
            sid = sc["scheme_id"]
            branch_meta = OrderedDict()
            branch_arrays = OrderedDict()
            any_unusable = False
            reasons = []
            statuses = OrderedDict()
            applied_map = OrderedDict()
            requested_map = OrderedDict()
            fallbacks = OrderedDict()
            for cid in sc["branches"]:
                requested = sc["branch_treatment_map"][cid]
                requested_map[cid] = requested
                fallback = False
                status_note = None
                applied_tid = requested
                base_v = None
                if requested == "N0":
                    base_v = get_variant(cid, "N0")
                    applied_tid = "N0"
                    status_note = (
                        "not_applicable_identity_retained"
                        if (sc.get("requested_treatment") != "N0" and
                            bool(sc.get("branch_nonapplicable_identity_"
                                        "retained", {}).get(cid, False)))
                        else "identity_requested")
                    usable_branch = bool(base_v["usable"])
                    if not usable_branch:
                        any_unusable = True
                        reasons.append(
                            f"{cid}:{base_v['unusable_reason'] or base_v['status']}")
                else:
                    v = get_variant(cid, requested)
                    if v["status"] == "not_applicable":
                        fallback = True
                        status_note = "not_applicable_identity_retained"
                        applied_tid = "N0"
                        base_v = get_variant(cid, "N0")
                        usable_branch = bool(base_v["usable"])
                        if not usable_branch:
                            any_unusable = True
                            reasons.append(
                                f"{cid}:{base_v['unusable_reason'] or 'identity_unusable_after_not_applicable'}")
                    elif v["status"] == "missing_reference":
                        status_note = "missing_reference"
                        usable_branch = False
                        any_unusable = True
                        applied_tid = requested
                        base_v = v
                        reasons.append(f"{cid}:missing_reference")
                    elif not v["usable"]:
                        status_note = str(v["status"])
                        usable_branch = False
                        any_unusable = True
                        applied_tid = requested
                        base_v = v
                        reasons.append(
                            f"{cid}:{v['unusable_reason'] or v['status']}")
                    else:
                        status_note = str(v["status"])
                        usable_branch = True
                        applied_tid = requested
                        base_v = v
                statuses[cid] = status_note
                applied_map[cid] = applied_tid
                fallbacks[cid] = bool(fallback)
                treatment_status_counts[
                    f"{sid}|{cid}|{status_note}"] += 1
                adaptation_status_counts[
                    f"{sid}|{cid}|{base_v.get('adaptation_status')}"] += 1
                meta_b = {
                    "component_id": cid,
                    "requested_treatment": requested,
                    "applied_treatment": applied_tid,
                    "branch_treatment_status": status_note,
                    "fallback_to_identity": bool(fallback),
                    "treatment_status_raw": base_v.get("status"),
                    "treatment_applied_raw": bool(base_v.get("applied")),
                    "treatment_reason": base_v.get("reason"),
                    "treatment_formula": base_v.get("treatment_formula"),
                    "restoration_formula": base_v.get("restoration_formula"),
                    "adaptation_policy": base_v.get("adaptation_policy"),
                    "adaptation_status": base_v.get("adaptation_status"),
                    "adapted_available": bool(base_v.get("adapted_available")),
                    "fft_used": bool(base_v.get("fft_used")),
                    "adapted_shape": base_v.get("adapted_shape"),
                    "native_shape": base_v.get("native_shape"),
                    "valid_fraction": base_v.get("valid_fraction"),
                    "n_valid_elements": base_v.get("n_valid_elements"),
                    "template_info": base_v.get("template_info"),
                    "reference_protocol": base_v.get("reference_protocol"),
                    "reference_is_formal_independent_static_reference":
                        base_v.get(
                            "reference_is_formal_independent_static_"
                            "reference"),
                    "reference_independent_of_instance":
                        base_v.get("reference_independent_of_instance"),
                    "region_name": base_v.get("nh_region_name"),
                    "region_mask_n_cells":
                        base_v.get("nh_region_mask_n_cells"),
                    "region_mask_source": base_v.get("nh_region_source"),
                    "usable": bool(usable_branch),
                    "unusable_reason": (None if usable_branch else
                                        (base_v.get("unusable_reason") or
                                         base_v.get("status"))),
                }
                branch_meta[cid] = meta_b
                if usable_branch:
                    branch_arrays[cid] = {
                        "array": base_v["array"],
                        "mask": base_v["mask"],
                    }
            entry = {
                "global_index": gi,
                "instance_id": iid,
                "subject": subject,
                "label": label,
                "class_name": class_name,
                "split_side": side,
                "scheme_id": sid,
                "usable": bool(not any_unusable),
                "unusable_reasons": reasons,
                "branches": branch_meta,
                "branch_arrays": branch_arrays if not any_unusable else {},
                "branch_treatment_status": statuses,
                "branch_applied_treatment": applied_map,
                "branch_requested_treatment": requested_map,
                "branch_fallback_to_identity": fallbacks,
                "reference": ref_record,
                "native_N": int(nm.get("N_native", 0)),
                "native_hz": float(nm.get("native_hz", 0.0)),
                "duration_support_sec": float(
                    nm.get("duration_support_sec", 0.0) or 0.0),
                "native_valid_fraction": float(np.asarray(
                    loaded["V"]).mean()) if np.asarray(
                    loaded["V"]).size else 0.0,
            }
            entries_by_scheme[sid][gi] = entry
        processed += 1
        if verbose and (processed % 20 == 0 or processed == total_instances):
            print(json.dumps({
                "dataset": ds, "fold": int(fold),
                "prepared_instances": processed,
                "total_instances": total_instances,
                "elapsed_sec": round(time.time() - t0, 2),
            }, ensure_ascii=False), flush=True)

    scheme_entries = OrderedDict()
    for sid in entries_by_scheme:
        scheme_entries[sid] = OrderedDict()
        gi_map = entries_by_scheme[sid]
        for side in ("train", "val", "test"):
            idxs = [int(i) for i in sides_indices.get(side, [])]
            scheme_entries[sid][side] = [gi_map[i] for i in idxs if i in
                                         gi_map]
    meta = {
        "dataset": ds,
        "fold": int(fold),
        "target_T": int(target_T),
        "needed_components": needed_components,
        "treatment_status_counts": dict(treatment_status_counts),
        "adaptation_status_counts": dict(adaptation_status_counts),
        "reference_selection_counts": dict(reference_selection_counts),
        "reference_selections": reference_selections,
        "n_processed_instances": int(processed),
        "prepare_elapsed_sec": float(time.time() - t0),
    }
    return scheme_entries, meta


def compute_family_support_and_exclusions(scheme_entries, schemes,
                                          sides_indices):
    """Common evaluable support across all requested schemes + exclusions.

    The protocol requires compared schemes to share the same evaluable
    instance support.  Therefore the comparison support is the intersection
    of usable instances across *all* configured requested schemes on each
    split side.  Per-family-only intersections are also recorded for
    diagnostics, but scheme inputs/training/evaluation use the global common
    support.  Unavailable/excluded counts and reasons are reported per scheme
    and split side (no imputation).
    """
    configured = [sc for sc in schemes if sc.get("configured")]
    all_sids = [sc["scheme_id"] for sc in configured]
    families = OrderedDict()
    for sc in configured:
        families.setdefault(sc["family"], []).append(sc["scheme_id"])
    expected = {side: [int(i) for i in sides_indices.get(side, [])]
                for side in ("train", "val", "test")}
    maps = {sid: {side: {int(e["global_index"]): e
                         for e in scheme_entries[sid][side]}
                  for side in ("train", "val", "test")}
            for sid in all_sids}
    global_common = OrderedDict()
    global_info = OrderedDict()
    for side in ("train", "val", "test"):
        exp = expected[side]
        common = [gi for gi in exp
                  if all(gi in maps[sid][side] and
                         maps[sid][side][gi]["usable"] for sid in all_sids)]
        ids = [maps[all_sids[0]][side][gi]["instance_id"] for gi in common]
        global_common[side] = common
        global_info[side] = {
            "n_expected_split": len(exp),
            "n_common": len(common),
            "coverage_of_expected_split": (
                float(len(common) / len(exp)) if exp else None),
            "n_excluded": int(len(exp) - len(common)),
            "common_instance_ids": ids,
            "common_instance_ids_hash": _stable_hash(ids),
            "common_global_indices": common,
        }
    out = {
        "support_scope": "intersection_across_all_configured_requested_"
                         "schemes",
        "schemes_in_scope": list(all_sids),
        "families": OrderedDict(),
        "per_scheme": OrderedDict(),
    }
    for fam, sids in families.items():
        fam_info = OrderedDict()
        for side in ("train", "val", "test"):
            exp = expected[side]
            fam_only = [gi for gi in exp
                        if all(gi in maps[sid][side] and
                               maps[sid][side][gi]["usable"]
                               for sid in sids)]
            d = dict(global_info[side])
            d["n_family_only_common"] = len(fam_only)
            d["global_common_equals_family_only_common"] = bool(
                fam_only == global_common[side])
            fam_info[side] = d
        out["families"][fam] = {
            "family": fam,
            "schemes": list(sids),
            "sides": global_common,
            "summary": fam_info,
        }
        for sid in sids:
            per = OrderedDict()
            for side in ("train", "val", "test"):
                exp = expected[side]
                exp_set = set(exp)
                entries = scheme_entries[sid][side]
                usable = {int(e["global_index"]) for e in entries
                          if e["usable"]}
                usable_in_exp = usable & exp_set
                common_set = set(global_common[side])
                reason_counter = Counter()
                for e in entries:
                    gi = int(e["global_index"])
                    if e["usable"] or gi not in exp_set:
                        continue
                    if not e["unusable_reasons"]:
                        reason_counter["unspecified_unusable"] += 1
                    for r in e["unusable_reasons"]:
                        comp, _, reason = str(r).partition(":")
                        reason_counter[f"{reason or comp}"] += 1
                per[side] = {
                    "n_expected_split": len(exp),
                    "n_usable_scheme": len(usable_in_exp),
                    "n_family_common": len(common_set),
                    "n_excluded_by_scheme_unavailable":
                        int(len(exp_set - usable_in_exp)),
                    "n_usable_in_scheme_but_excluded_by_family_common":
                        int(len(usable_in_exp - common_set)),
                    "n_total_excluded": int(len(exp_set - common_set)),
                    "coverage_of_expected_split": (
                        float(len(common_set) / len(exp)) if exp else None),
                    "unavailable_reason_counts":
                        dict(sorted(reason_counter.items())),
                }
            out["per_scheme"][sid] = {
                "family": [k for k, v in families.items()
                           if sid in v][0],
                "sides": per,
            }
    return out


# ---------------------------------------------------------------------------
# Normalization helpers (end-to-end branch input / frozen branch embeddings)
# ---------------------------------------------------------------------------
def _stack_masks_list(masks, n, input_shape):
    if masks is None:
        return None
    if isinstance(masks, np.ndarray):
        m = np.asarray(masks, dtype=bool)
        if m.ndim == len(input_shape):
            m = m[None]
        if m.shape != (n,) + tuple(input_shape):
            raise ValueError(f"mask shape {m.shape} != {(n,) + tuple(input_shape)}")
        return m
    if len(masks) != n:
        raise ValueError(f"mask count {len(masks)} != {n}")
    if all(m is None for m in masks):
        return None
    out = np.ones((n,) + tuple(input_shape), dtype=bool)
    for i, m in enumerate(masks):
        if m is None:
            continue
        mm = np.asarray(m, dtype=bool)
        if tuple(mm.shape) != tuple(input_shape):
            raise ValueError(f"mask[{i}] shape {mm.shape} != {input_shape}")
        out[i] = mm
    return out


def compute_branch_normalization(arrays, masks, template_info,
                                 encoder_config=None):
    cfg = ENC.merge_encoder_config(encoder_config)
    template = str(template_info["template"])
    shape = tuple(int(x) for x in template_info["input_shape"])
    x = _stack_branch_arrays(arrays, shape)
    n = int(x.shape[0])
    m = _stack_masks_list(masks, n, shape)
    identity = bool(template == "LowDimEncoder" and
                    str(cfg.get("lowdim_mode", "identity_retain")) ==
                    "identity_retain")
    if identity or bool(template_info.get("is_binary", False)):
        return 0.0, 1.0
    if m is None:
        vals = x.astype(np.float64).reshape(-1)
    else:
        vals = x[m].astype(np.float64).reshape(-1)
    if vals.size == 0:
        raise ValueError("source train support has no valid values")
    if not bool(np.isfinite(vals).all()):
        raise ValueError("source train values contain non-finite values")
    mean = float(np.mean(vals))
    raw_std = float(np.std(vals))
    std = raw_std if raw_std > 1e-8 else 1.0
    return mean, std


def compute_embedding_standardization(Z_train):
    z = np.asarray(Z_train, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0:
        raise ValueError("fusion embeddings empty")
    mean = z.mean(axis=0)
    std = z.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------------------
# DomainBed algorithm construction / balanced source-domain batches / training
# ---------------------------------------------------------------------------
def make_algorithm_model(algorithm, input_dim, num_classes, num_domains,
                         dataset, featurizer_config, hparams_overrides=None,
                         lr=None, weight_decay=None, seed=0):
    """Instantiate an unmodified DomainBed algorithm with a Stage-3 featurizer.

    Returns ``(model, hp_defaults, hp_final)`` where ``hp_final`` includes the
    exact hparams registered and used, plus the model-layer featurizer hook.
    """
    from domainbed import algorithms as ALG
    from domainbed import hparams_registry as HR

    alg = str(algorithm)
    if alg not in STAGE3_ALGORITHMS:
        raise ValueError(f"Unsupported Stage-3 algorithm {alg!r}; allowed: "
                         f"{list(STAGE3_ALGORITHMS)}")
    hp_defaults = {k: v for k, v in HR.default_hparams(alg, dataset).items()}
    hp = copy.deepcopy(hp_defaults)
    if lr is not None:
        hp["lr"] = float(lr)
        if alg == "DANN":
            hp["lr_g"] = float(lr)
            hp["lr_d"] = float(lr)
    if weight_decay is not None:
        hp["weight_decay"] = float(weight_decay)
        if alg == "DANN":
            hp["weight_decay_g"] = float(weight_decay)
    if hparams_overrides:
        for k, v in dict(hparams_overrides).items():
            if k not in hp:
                raise ValueError(
                    f"Unknown hparam override {k!r} for algorithm {alg}; "
                    f"registered keys: {sorted(hp.keys())}")
            hp[k] = v
    hp["tactile_stage3_featurizer_config"] = copy.deepcopy(featurizer_config)
    hp["tactile_stage3_algorithm"] = alg
    cls = ALG.get_algorithm_class(alg)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = cls((int(input_dim),), int(num_classes), int(num_domains), hp)
    return model, hp_defaults, hp


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


def model_capacity_summary(model, algorithm):
    out = {
        "total_parameters": count_parameters(model),
        "featurizer_parameters": (
            count_parameters(model.featurizer)
            if hasattr(model, "featurizer") else None),
        "classifier_parameters": (
            count_parameters(model.classifier)
            if hasattr(model, "classifier") else None),
        "discriminator_parameters": (
            count_parameters(model.discriminator)
            if hasattr(model, "discriminator") else 0),
        "class_embeddings_parameters": (
            count_parameters(model.class_embeddings)
            if hasattr(model, "class_embeddings") else 0),
        "trainable_parameters": int(sum(
            p.numel() for p in model.parameters() if p.requires_grad)),
    }
    if hasattr(model, "featurizer") and hasattr(model.featurizer, "config"):
        try:
            out["featurizer_config"] = model.featurizer.config()
        except Exception:
            out["featurizer_config"] = None
    return out


def _domain_stream(indices, rng):
    queue = []
    pos = 0

    def draw(n):
        nonlocal queue, pos
        out = []
        while len(out) < int(n):
            if pos >= len(queue):
                queue = rng.permutation(np.asarray(indices, dtype=np.int64))
                pos = 0
            take = min(int(n) - len(out), len(queue) - pos)
            out.extend(queue[pos:pos + take].tolist())
            pos += take
        return np.asarray(out, dtype=np.int64)
    return draw


def _eval_model_probs(model, X, device, batch_size=64):
    model.eval()
    n = int(len(X))
    logits_list = []
    with torch.no_grad():
        for s in range(0, n, max(1, int(batch_size))):
            xb = torch.as_tensor(np.asarray(X[s:s + batch_size],
                                            dtype=np.float32),
                                 dtype=torch.float32, device=device)
            lg = model.predict(xb)
            if isinstance(lg, tuple):
                lg = lg[0]
            logits_list.append(lg.detach().cpu().numpy().astype(np.float32))
    if logits_list:
        logits = np.concatenate(logits_list, axis=0)
    else:
        logits = np.zeros((0, getattr(model, "num_classes", 0)),
                          dtype=np.float32)
    # stable softmax in float64
    z = logits.astype(np.float64)
    if z.size:
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        probs = (e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)
                 ).astype(np.float32)
    else:
        probs = np.zeros_like(logits, dtype=np.float32)
    preds = probs.argmax(axis=1).astype(np.int64) if len(probs) else \
        np.zeros((0,), dtype=np.int64)
    return logits, probs, preds


def _ce_from_probs(y, probs):
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0:
        return None
    p = np.asarray(probs, dtype=np.float64)
    pt = p[np.arange(len(y)), y]
    return float(np.mean(-np.log(np.clip(pt, 1e-12, 1.0))))


def _state_dict_cpu(module):
    return {k: v.detach().cpu().clone()
            for k, v in module.state_dict().items()}


def train_stage3_algorithm(
        X_train, y_train, subjects_train,
        X_val, y_val, X_test, y_test,
        *, algorithm, input_dim, class_names, featurizer_config,
        lr=1e-3, weight_decay=0.0, epochs=40, patience=12,
        batch_size=32, seed=0, device="cpu",
        hparam_overrides=None, dataset="TactileStage3",
        steps_per_epoch=None, eval_batch_size=64, log_prefix=None):
    """Train one DomainBed algorithm on family-common source splits.

    Each complete instance is one row; CE is averaged with equal per-instance
    weight.  Model selection uses only source-domain validation CE; the outer
    test split is evaluated once at the best source-val checkpoint.
    """
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(device)
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.int64)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.int64)
    subjects_train = np.asarray([str(s) for s in subjects_train], dtype=object)
    if len(y_train) == 0 or len(y_val) == 0 or len(y_test) == 0:
        raise ValueError("empty train/val/test support")
    n_classes = len(class_names)
    domain_names = sorted(set(str(s) for s in subjects_train))
    if len(domain_names) < 2:
        raise ValueError(
            f"algorithm {algorithm} requires >=2 source subject domains; "
            f"got {domain_names}; cannot form domain minibatches")
    dom_pos = {s: np.where(subjects_train == s)[0].astype(np.int64)
               for s in domain_names}
    n_domains = len(domain_names)
    per_domain = max(2, int(batch_size) // int(n_domains))
    effective_batch = per_domain * n_domains
    n_steps = (int(steps_per_epoch) if steps_per_epoch is not None and
               int(steps_per_epoch) > 0 else
               max(1, int(math.ceil(len(y_train) / float(effective_batch)))))

    model, hp_defaults, hp_final = make_algorithm_model(
        algorithm, input_dim, n_classes, n_domains, dataset,
        featurizer_config, hparams_overrides=hparam_overrides, lr=lr,
        weight_decay=weight_decay, seed=seed)
    model = model.to(device)
    capacity = model_capacity_summary(model, algorithm)

    rng = np.random.RandomState(int(seed) + 12345)
    draws = {s: _domain_stream(dom_pos[s], rng) for s in domain_names}
    prior_counts = np.bincount(y_train, minlength=n_classes).astype(
        np.float64)
    prior = prior_counts / max(float(prior_counts.sum()), 1.0)
    prior_pred = int(np.argmax(prior))

    history = []
    best = {
        "epoch": -1,
        "val_ce": float("inf"),
        "val_accuracy": None,
        "val_macro_f1": None,
        "state_dict_cpu": None,
    }
    epochs_no_improve = 0
    epochs_completed = 0
    t_train0 = time.time()
    for epoch in range(1, int(epochs) + 1):
        t_ep = time.time()
        model.train()
        update_metrics = {}
        update_count = 0
        for step in range(n_steps):
            minibatches = []
            for s in domain_names:
                idx = draws[s](per_domain)
                xb = torch.as_tensor(
                    np.ascontiguousarray(X_train[idx], dtype=np.float32),
                    dtype=torch.float32, device=device)
                yb = torch.as_tensor(y_train[idx], dtype=torch.int64,
                                     device=device)
                minibatches.append((xb, yb))
            result = model.update(minibatches)
            if isinstance(result, dict):
                for k, v in result.items():
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        fv = None
                    if fv is not None:
                        update_metrics[k] = update_metrics.get(k, 0.0) + fv
                        if not np.isfinite(fv):
                            raise FloatingPointError(
                                f"Non-finite {algorithm} update metric "
                                f"{k}={fv} at epoch {epoch} step {step + 1}")
            update_count += 1
        for k in list(update_metrics.keys()):
            update_metrics[k] = float(update_metrics[k] / max(1, update_count))
        _, probs_tr, _ = _eval_model_probs(model, X_train, device,
                                           eval_batch_size)
        _, probs_va, _ = _eval_model_probs(model, X_val, device,
                                           eval_batch_size)
        train_ce = _ce_from_probs(y_train, probs_tr)
        val_ce = _ce_from_probs(y_val, probs_va)
        val_metrics = EV.classification_full_metrics(
            y_val, probs_va, class_names, prior=prior, prior_pred=prior_pred)
        if val_ce is None or not np.isfinite(val_ce):
            raise FloatingPointError(f"Non-finite validation CE at epoch "
                                     f"{epoch}")
        epochs_completed = epoch
        rec = {
            "epoch": int(epoch),
            "train_ce": train_ce,
            "val_ce": float(val_ce),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1_present_classes":
                val_metrics["macro_f1_present_classes"],
            "update_metrics": update_metrics,
            "epoch_time_sec": float(time.time() - t_ep),
            "is_best": False,
        }
        improved = bool(val_ce < best["val_ce"] - 1e-12)
        if improved:
            best.update({
                "epoch": int(epoch),
                "val_ce": float(val_ce),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1_present_classes"],
                "state_dict_cpu": _state_dict_cpu(model),
            })
            rec["is_best"] = True
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        history.append(rec)
        if log_prefix is not None:
            print(json.dumps({
                "log_prefix": log_prefix,
                "algorithm": algorithm,
                "epoch": int(epoch),
                "train_ce": (round(train_ce, 6)
                             if train_ce is not None else None),
                "val_ce": round(float(val_ce), 6),
                "val_acc": val_metrics["accuracy"],
                "val_macro_f1":
                    val_metrics["macro_f1_present_classes"],
                "best_epoch": best["epoch"],
                "epochs_no_improve": epochs_no_improve,
            }, ensure_ascii=False), flush=True)
        if patience is not None and int(patience) > 0 and \
                epochs_no_improve >= int(patience):
            break
    train_elapsed = time.time() - t_train0
    if best["state_dict_cpu"] is None:
        raise RuntimeError("No finite validation checkpoint selected")
    model.load_state_dict({k: v.to(device)
                           for k, v in best["state_dict_cpu"].items()})
    model.eval()
    logits_tr, probs_tr, pred_tr = _eval_model_probs(
        model, X_train, device, eval_batch_size)
    logits_va, probs_va, pred_va = _eval_model_probs(
        model, X_val, device, eval_batch_size)
    logits_te, probs_te, pred_te = _eval_model_probs(
        model, X_test, device, eval_batch_size)
    metrics = {
        "train": EV.classification_full_metrics(
            y_train, probs_tr, class_names, prior=prior,
            prior_pred=prior_pred),
        "val": EV.classification_full_metrics(
            y_val, probs_va, class_names, prior=prior,
            prior_pred=prior_pred),
        "outer_test": EV.classification_full_metrics(
            y_test, probs_te, class_names, prior=prior,
            prior_pred=prior_pred),
    }
    metrics["val"]["ce"] = _ce_from_probs(y_val, probs_va)
    metrics["outer_test"]["ce"] = _ce_from_probs(y_test, probs_te)
    metrics["train"]["ce"] = _ce_from_probs(y_train, probs_tr)
    return {
        "model": model,
        "history": history,
        "best": {
            "epoch": int(best["epoch"]),
            "val_ce": float(best["val_ce"]),
            "val_accuracy": best["val_accuracy"],
            "val_macro_f1_present_classes": best["val_macro_f1"],
            "state_dict_cpu": best["state_dict_cpu"],
            "selection_criterion": "minimum source-domain validation CE "
                                   "(outer test not used)",
            "outer_test_used_for_model_selection": False,
        },
        "metrics": metrics,
        "probs": {"train": probs_tr, "val": probs_va,
                  "outer_test": probs_te},
        "preds": {"train": pred_tr, "val": pred_va,
                  "outer_test": pred_te},
        "logits": {"train": logits_tr, "val": logits_va,
                   "outer_test": logits_te},
        "prior": {
            "source": "family_common_source_train_labels",
            "counts": [int(x) for x in prior_counts.tolist()],
            "probabilities": [float(x) for x in prior.tolist()],
            "majority_class_index": int(prior_pred),
        },
        "class_names": [str(c) for c in class_names],
        "domain_names": domain_names,
        "n_domains": int(n_domains),
        "batch_sampling": {
            "scheme": "balanced_nonempty_source_subject_minibatches",
            "per_domain_per_step": int(per_domain),
            "effective_batch": int(effective_batch),
            "steps_per_epoch": int(n_steps),
            "source_subjects_always_included": True,
            "note": "every source subject contributes per_domain complete "
                    "instances each update; complete instance=one equal-"
                    "weight CE row",
        },
        "hparams_defaults": hp_defaults,
        "hparams": {k: v for k, v in hp_final.items()
                    if k != "tactile_stage3_featurizer_config"},
        "featurizer_config": copy.deepcopy(featurizer_config),
        "capacity": capacity,
        "training_config": {
            "algorithm": str(algorithm),
            "epochs_requested": int(epochs),
            "epochs_completed": int(epochs_completed),
            "early_stopping_patience": int(patience),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
            "selection_criterion": "minimum source-domain validation CE",
            "instance_weight_policy":
                "one complete instance = one row; equal per-instance weight "
                "in CE; no window replication",
            "optimizer_and_algorithm_update":
                "unmodified domainbed.algorithms class update()",
        },
        "timing": {
            "train_loop_sec": float(train_elapsed),
            "epochs": int(epochs_completed),
        },
        "epochs_completed": int(epochs_completed),
    }


# ---------------------------------------------------------------------------
# Checkpoint saving / loading with reproducible forward
# ---------------------------------------------------------------------------
def branch_encoder_checkpoint_record(component_id, br, extra=None):
    rec = {
        "component_id": str(component_id),
        "template": str(br.template),
        "template_info": copy.deepcopy(br.template_info),
        "encoder_config": copy.deepcopy(br.encoder_config),
        "input_shape": [int(x) for x in br.input_shape],
        "latent_dim": int(br.latent_dim),
        "is_binary": bool(br.is_binary),
        "identity_retain": bool(br.identity_retain),
        "input_mean": float(br.input_mean),
        "input_std": float(br.input_std),
        "n_parameters": count_parameters(br.module),
        "encoder_state_dict": _state_dict_cpu(br),
    }
    if extra:
        rec.update(extra)
    return rec


def save_stage3_checkpoint(path, checkpoint):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ckpt = copy.deepcopy(checkpoint)
    ckpt["schema"] = ckpt.get("schema", STAGE3_CHECKPOINT_SCHEMA)
    ckpt["saved_unix"] = time.time()
    torch.save(ckpt, path)
    return {
        "path": os.path.abspath(path),
        "sha256": SD.sha256_file(path),
        "bytes": int(os.path.getsize(path)),
    }


class LoadedStage3Model:
    """Reconstructed Stage-3 checkpoint model for forward evaluation."""

    def __init__(self, checkpoint, model, branches, embedding_mean,
                 embedding_std, device):
        self.checkpoint = checkpoint
        self.model = model
        self.device = str(device)
        self.branches = branches  # OrderedDict cid -> FrozenBranchEncoder
        self.branch_order = [b["component_id"]
                             for b in checkpoint["branches"]]
        self.encoder_mode = str(checkpoint["encoder_mode"])
        self.embedding_mean = embedding_mean
        self.embedding_std = embedding_std
        self.class_names = list(checkpoint["class_names"])
        self.input_dim = int(checkpoint["input_dim"])
        self.dataset = checkpoint.get("dataset")
        self.fold = checkpoint.get("fold")
        self.scheme = checkpoint.get("scheme")
        self.algorithm = checkpoint.get("algorithm")

    def _predict_matrix(self, X, batch_size=64):
        model = self.model
        model.eval()
        X = np.asarray(X, dtype=np.float32)
        logits_list = []
        with torch.no_grad():
            for s in range(0, len(X), max(1, int(batch_size))):
                xb = torch.as_tensor(X[s:s + batch_size], dtype=torch.float32,
                                     device=self.device)
                lg = model.predict(xb)
                if isinstance(lg, tuple):
                    lg = lg[0]
                logits_list.append(lg.detach().cpu().numpy())
        logits = (np.concatenate(logits_list, axis=0) if logits_list else
                  np.zeros((0, len(self.class_names)), dtype=np.float32))
        z = logits.astype(np.float64)
        if z.size:
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            probs = (e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)
                     ).astype(np.float32)
        else:
            probs = np.zeros_like(logits, dtype=np.float32)
        preds = (probs.argmax(axis=1).astype(np.int64) if len(probs) else
                 np.zeros((0,), dtype=np.int64))
        return logits.astype(np.float32), probs, preds

    def predict_from_fusion_input(self, X):
        """Frozen mode: X is standardized concatenated branch embedding."""
        if self.encoder_mode != "frozen":
            raise ValueError("predict_from_fusion_input is only for frozen "
                             "encoder mode; use predict_from_branch_arrays")
        return self._predict_matrix(X)

    def predict_from_branch_arrays(self, branch_arrays, batch_size=64):
        """Run forward from adapted branch arrays (dict cid -> array/list).

        For frozen mode arrays are encoded by the saved branch encoders,
        concatenated, z-scored with saved source-train statistics and passed
        to the fusion featurizer + task head.  For end-to-end mode arrays are
        packed and passed to the saved packed-input featurizer.
        """
        if isinstance(branch_arrays, list):
            if len(branch_arrays) != len(self.branch_order):
                raise ValueError("branch array list length mismatch")
            branch_arrays = {cid: arr for cid, arr in
                             zip(self.branch_order, branch_arrays)}
        missing = [c for c in self.branch_order if c not in branch_arrays]
        if missing:
            raise ValueError(f"missing branch arrays: {missing}")
        if self.encoder_mode == "frozen":
            zs = []
            n_ref = None
            for cid in self.branch_order:
                br = self.branches[cid]
                arr = _stack_branch_arrays(branch_arrays[cid],
                                           br.input_shape)
                if n_ref is None:
                    n_ref = int(arr.shape[0])
                elif int(arr.shape[0]) != n_ref:
                    raise ValueError("branch batch size mismatch")
                zs.append(br.encode_numpy_arrays(arr, batch_size=batch_size))
            z = np.concatenate(zs, axis=1) if zs else \
                np.zeros((0, 0), dtype=np.float32)
            z = (z - self.embedding_mean) / self.embedding_std
            return self._predict_matrix(z, batch_size=batch_size)
        # end-to-end packed raw branch arrays
        n_ref = None
        stacks = {}
        for cid in self.branch_order:
            br_meta = next(b for b in self.checkpoint["branches"]
                           if b["component_id"] == cid)
            shape = tuple(br_meta["input_shape"])
            arr = _stack_branch_arrays(branch_arrays[cid], shape)
            if n_ref is None:
                n_ref = int(arr.shape[0])
            elif int(arr.shape[0]) != n_ref:
                raise ValueError("branch batch size mismatch")
            stacks[cid] = arr
        packed = []
        for i in range(int(n_ref or 0)):
            packed.append(np.concatenate([
                stacks[cid][i].reshape(-1).astype(np.float32)
                for cid in self.branch_order], axis=0))
        X = (np.stack(packed, axis=0) if packed else
             np.zeros((0, self.input_dim), dtype=np.float32))
        return self._predict_matrix(X, batch_size=batch_size)

    def predict(self, branch_arrays, batch_size=64):
        return self.predict_from_branch_arrays(branch_arrays, batch_size)


def load_stage3_checkpoint(path, device="cpu"):
    from domainbed import algorithms as ALG

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("schema") != STAGE3_CHECKPOINT_SCHEMA:
        raise ValueError(
            f"{path}: schema {ckpt.get('schema')!r} != "
            f"{STAGE3_CHECKPOINT_SCHEMA!r}")
    alg = str(ckpt["algorithm"])
    cls = ALG.get_algorithm_class(alg)
    hp = copy.deepcopy(ckpt["hparams"])
    hp["tactile_stage3_featurizer_config"] = copy.deepcopy(
        ckpt["featurizer_config"])
    hp["tactile_stage3_algorithm"] = alg
    model = cls((int(ckpt["input_dim"]),), int(ckpt["num_classes"]),
                int(ckpt["num_domains"]), hp)
    sd = ckpt["algorithm_state_dict"]
    # GroupDRO registers an empty buffer q until its first update; size it to
    # the saved per-domain weights before strict loading.
    if alg == "GroupDRO" and "q" in sd:
        model.q = torch.zeros_like(sd["q"])
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    branches = OrderedDict()
    if str(ckpt["encoder_mode"]) == "frozen":
        for br in ckpt["branches"]:
            fb = FrozenBranchEncoder(
                br["template_info"], br["encoder_config"],
                input_mean=br["input_mean"], input_std=br["input_std"],
                latent_dim=br["latent_dim"])
            fb.load_state_dict(br["encoder_state_dict"], strict=True)
            fb.to(device)
            fb.eval()
            branches[br["component_id"]] = fb
    emb = ckpt.get("embedding_standardization") or {}
    if str(ckpt["encoder_mode"]) == "frozen":
        mean = np.asarray(emb.get("mean", [0.0] * int(ckpt["input_dim"])),
                          dtype=np.float32)
        std = np.asarray(emb.get("std", [1.0] * int(ckpt["input_dim"])),
                         dtype=np.float32)
        std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    else:
        mean = np.zeros((int(ckpt["input_dim"]),), dtype=np.float32)
        std = np.ones((int(ckpt["input_dim"]),), dtype=np.float32)
    return LoadedStage3Model(ckpt, model, branches, mean, std, device)


# ---------------------------------------------------------------------------
# Metrics / prediction CSV helpers and artifact aggregation
# ---------------------------------------------------------------------------
def _class_coverage_from_entries(entries, class_names):
    counts = {str(c): 0 for c in class_names}
    for e in entries:
        cn = str(e.get("class_name"))
        counts[cn] = counts.get(cn, 0) + 1
    n = int(len(entries))
    present = [str(c) for c in class_names if counts.get(str(c), 0) > 0]
    missing = [str(c) for c in class_names if counts.get(str(c), 0) == 0]
    return {
        "n_instances": n,
        "per_class_counts": counts,
        "present_classes": present,
        "missing_classes": missing,
        "n_present_classes": len(present),
        "n_missing_classes": len(missing),
    }


def write_predictions_csv(path, entries, y_true, y_pred, probs,
                          class_names, *, dataset, fold, scheme, algorithm,
                          split_side, held_out_identity):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = [
        "dataset", "fold", "scheme", "algorithm", "held_out_identity",
        "split_side", "global_index", "instance_id", "subject", "class_name",
        "true_label", "pred_label", "pred_class_name", "prob_true_class",
        "outer_test_used_for_model_selection",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for j, e in enumerate(entries):
            tl = int(y_true[j])
            pl = int(y_pred[j])
            w.writerow({
                "dataset": dataset,
                "fold": int(fold),
                "scheme": scheme,
                "algorithm": algorithm,
                "held_out_identity": held_out_identity,
                "split_side": split_side,
                "global_index": int(e["global_index"]),
                "instance_id": e["instance_id"],
                "subject": e["subject"],
                "class_name": e["class_name"],
                "true_label": tl,
                "pred_label": pl,
                "pred_class_name": (class_names[pl]
                                    if 0 <= pl < len(class_names) else ""),
                "prob_true_class": (float(probs[j, tl])
                                    if probs.size and
                                    0 <= tl < probs.shape[1] else None),
                "outer_test_used_for_model_selection": False,
            })


def _mean_std(values):
    arr = np.asarray([v for v in values if v is not None and
                      np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None,
                "max": None}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def result_summary_row(r):
    val = r.get("metrics", {}).get("source_val", {})
    test = r.get("metrics", {}).get("outer_test", {})
    held = r.get("held_out_identity") or {}
    held_id = held.get("subject")
    if held_id is None:
        held_id = f"session_fold_{held.get('fold', r.get('fold'))}"
    return {
        "dataset": r["dataset"],
        "fold": int(r["fold"]),
        "held_out_identity": held_id,
        "scheme": r["scheme"],
        "scheme_family": r.get("scheme_config", {}).get("family"),
        "treatment_requested":
            r.get("scheme_config", {}).get("requested_treatment"),
        "algorithm": r["algorithm"],
        "encoder_mode": r.get("encoder_mode"),
        "task_version": r.get("task_version"),
        "task_card_sha256": r.get("task_card_sha256"),
        "split_hash": r.get("split_hash"),
        "fold_hash": r.get("fold_hash"),
        "T": int(r.get("target_T")),
        "n_train": int(r["n_train"]),
        "n_val": int(r["n_val"]),
        "n_test_outer": int(r["n_test_outer"]),
        "n_train_expected": int(r.get("n_train_expected_split", 0)),
        "n_val_expected": int(r.get("n_val_expected_split", 0)),
        "n_test_expected": int(r.get("n_test_outer_expected_split", 0)),
        "train_coverage_of_split": r.get("coverage", {}).get(
            "train", {}).get("coverage_of_expected_split"),
        "val_coverage_of_split": r.get("coverage", {}).get(
            "val", {}).get("coverage_of_expected_split"),
        "test_coverage_of_split": r.get("coverage", {}).get(
            "outer_test", {}).get("coverage_of_expected_split"),
        "source_val_ce": val.get("ce"),
        "source_val_accuracy": val.get("accuracy"),
        "source_val_macro_f1_present_classes":
            val.get("macro_f1_present_classes"),
        "source_val_class_coverage_fraction":
            val.get("class_coverage_fraction"),
        "source_val_missing_classes": val.get("missing_reference_classes"),
        "source_val_no_input_prior_ce": val.get("no_input_prior_ce"),
        "source_val_no_input_prior_accuracy":
            val.get("no_input_prior_accuracy"),
        "source_val_no_input_prior_macro_f1":
            val.get("no_input_prior_macro_f1_present_classes"),
        "outer_test_ce": test.get("ce"),
        "outer_test_accuracy": test.get("accuracy"),
        "outer_test_macro_f1_present_classes":
            test.get("macro_f1_present_classes"),
        "outer_test_class_coverage_fraction":
            test.get("class_coverage_fraction"),
        "outer_test_missing_classes":
            test.get("missing_reference_classes"),
        "outer_test_no_input_prior_ce": test.get("no_input_prior_ce"),
        "outer_test_no_input_prior_accuracy":
            test.get("no_input_prior_accuracy"),
        "outer_test_no_input_prior_macro_f1":
            test.get("no_input_prior_macro_f1_present_classes"),
        "best_epoch": r.get("best_checkpoint", {}).get("epoch"),
        "epochs_completed": r.get("training_config", {}).get(
            "epochs_completed"),
        "n_parameters_total": r.get("capacity", {}).get(
            "total_parameters"),
        "n_parameters_featurizer": r.get("capacity", {}).get(
            "featurizer_parameters"),
        "n_parameters_encoder_sum": r.get("capacity", {}).get(
            "encoder_parameters_sum"),
        "checkpoint_path": r.get("best_checkpoint", {}).get("path"),
        "checkpoint_sha256": r.get("best_checkpoint", {}).get("sha256"),
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_encoder_fit": False,
        "completed": bool(r.get("completed", False)),
        "wall_time_sec": r.get("timing", {}).get("fold_total_sec"),
    }


def aggregate_stage3(out_root, datasets, scheme_ids, algorithms,
                     expected_n_folds_by_dataset=None,
                     task_version=SPECS.TASK_VERSION):
    out_root = os.path.abspath(out_root)
    all_rows = []
    ds_summaries = OrderedDict()
    completion_rows = []
    checkpoint_entries = []
    coverage_rows = []
    for ds in datasets:
        ds_dir = os.path.join(out_root, ds)
        results = []
        if os.path.isdir(ds_dir):
            for fname in sorted(os.listdir(ds_dir)):
                if not fname.startswith("fold_"):
                    continue
                fold_path = os.path.join(ds_dir, fname)
                if not os.path.isdir(fold_path):
                    continue
                for sid in scheme_ids:
                    for alg in algorithms:
                        rp = os.path.join(fold_path, sid, alg, "results.json")
                        if os.path.exists(rp):
                            with open(rp, encoding="utf-8") as f:
                                results.append(json.load(f))
        results.sort(key=lambda r: (int(r["fold"]), str(r["scheme"]),
                                    str(r["algorithm"])))
        ds_rows = [result_summary_row(r) for r in results]
        all_rows.extend(ds_rows)
        expected_folds = (sorted(int(x) for x in
                                 expected_n_folds_by_dataset.get(ds, []))
                          if expected_n_folds_by_dataset else
                          sorted({int(r["fold"]) for r in results}))
        missing = []
        for fid in expected_folds:
            for sid in scheme_ids:
                for alg in algorithms:
                    if not any(int(r["fold"]) == fid and r["scheme"] == sid
                               and r["algorithm"] == alg for r in results):
                        missing.append({"fold": int(fid), "scheme": sid,
                                        "algorithm": alg})
        ds_summaries[ds] = {
            "dataset": ds,
            "task_version": task_version,
            "schemes": list(scheme_ids),
            "algorithms": list(algorithms),
            "n_folds_expected": len(expected_folds),
            "n_folds_completed_any": len(sorted(
                {int(r["fold"]) for r in results})),
            "n_runs_expected": len(expected_folds) * len(scheme_ids) *
                               len(algorithms),
            "n_runs_completed": len(results),
            "n_runs_missing": len(missing),
            "completed_folds_by_scheme": {
                sid: sorted({int(r["fold"]) for r in results
                             if r["scheme"] == sid})
                for sid in scheme_ids},
            "missing_runs": missing,
            "aggregation": "mean/std across completed LOSO folds grouped by "
                           "dataset x scheme x algorithm; ddof=0",
            "metrics_by_scheme_algorithm": {},
        }
        for sid in scheme_ids:
            for alg in algorithms:
                sub = [r for r in ds_rows if r["scheme"] == sid and
                       r["algorithm"] == alg]
                keys = [
                    "source_val_ce", "source_val_accuracy",
                    "source_val_macro_f1_present_classes",
                    "source_val_no_input_prior_ce",
                    "source_val_no_input_prior_accuracy",
                    "outer_test_ce", "outer_test_accuracy",
                    "outer_test_macro_f1_present_classes",
                    "outer_test_class_coverage_fraction",
                    "outer_test_no_input_prior_ce",
                    "outer_test_no_input_prior_accuracy",
                    "train_coverage_of_split", "val_coverage_of_split",
                    "test_coverage_of_split", "best_epoch",
                    "epochs_completed", "n_parameters_total",
                    "n_parameters_featurizer", "n_parameters_encoder_sum",
                    "wall_time_sec",
                ]
                ds_summaries[ds]["metrics_by_scheme_algorithm"][
                    f"{sid}__{alg}"] = {
                    "n_completed": len(sub),
                    "metrics": {k: _mean_std([r.get(k) for r in sub])
                                for k in keys},
                }
        for r in results:
            cp = r.get("best_checkpoint", {})
            checkpoint_entries.append({
                "dataset": r["dataset"], "fold": int(r["fold"]),
                "scheme": r["scheme"], "algorithm": r["algorithm"],
                "path": cp.get("path"), "sha256": cp.get("sha256"),
                "bytes": cp.get("bytes"),
                "encoder_mode": r.get("encoder_mode"),
                "task_version": r.get("task_version"),
                "split_hash": r.get("split_hash"),
                "fold_hash": r.get("fold_hash"),
                "task_card_sha256": r.get("task_card_sha256"),
                "cache_manifest_sha256": r.get("cache_manifest_sha256"),
                "scheme_config_hash": r.get("scheme_config_hash"),
                "encoder_config_hash": r.get("encoder_config_hash"),
                "best_epoch": cp.get("epoch"),
                "best_val_ce": cp.get("val_ce"),
                "outer_test_accuracy": r.get("metrics", {}).get(
                    "outer_test", {}).get("accuracy"),
                "outer_test_macro_f1":
                    r.get("metrics", {}).get("outer_test", {}).get(
                        "macro_f1_present_classes"),
            })
        # coverage / exclusion rows per completed run
        for r in results:
            cov = r.get("coverage") or {}
            for side_key, side_label in (("train", "source_train"),
                                         ("val", "source_val"),
                                         ("outer_test", "outer_test")):
                cs = cov.get(side_key, {})
                coverage_rows.append({
                    "dataset": r["dataset"], "fold": int(r["fold"]),
                    "scheme": r["scheme"], "algorithm": r["algorithm"],
                    "split_side": side_label,
                    "n_expected": cs.get("n_expected_split",
                                         r.get("n_train_expected_split")),
                    "n_used": cs.get("n_common"),
                    "coverage_of_split": cs.get(
                        "coverage_of_expected_split"),
                    "n_excluded_scheme_unavailable":
                        cs.get("n_excluded_by_scheme_unavailable"),
                    "n_excluded_by_family_common":
                        cs.get("n_usable_in_scheme_but_excluded_by_family_"
                               "common"),
                    "unavailable_reason_counts": json.dumps(
                        cs.get("unavailable_reason_counts", {}),
                        ensure_ascii=False, sort_keys=True),
                })
    if all_rows:
        _write_csv(os.path.join(out_root, "all_fold_metrics.csv"), all_rows)
    _write_csv(os.path.join(out_root, "summary_by_dataset.csv"),
               [{
                   "dataset": ds,
                   "task_version": task_version,
                   "n_folds_expected": s["n_folds_expected"],
                   "n_runs_expected": s["n_runs_expected"],
                   "n_runs_completed": s["n_runs_completed"],
                   "n_runs_missing": s["n_runs_missing"],
               } for ds, s in ds_summaries.items()])
    SD._write_json(os.path.join(out_root, "summary_by_dataset.json"), {
        "schema": STAGE3_SCHEMA,
        "task_version": task_version,
        "datasets": ds_summaries,
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_encoder_fit": False,
        "test_labels_used_for_fit_or_selection": False,
    })
    # flat comparison table
    flat_rows = []
    for ds, s in ds_summaries.items():
        for key, block in s["metrics_by_scheme_algorithm"].items():
            sid, alg = key.split("__", 1)
            m = block["metrics"]
            flat_rows.append({
                "dataset": ds, "scheme": sid, "algorithm": alg,
                "n_completed": block["n_completed"],
                "source_val_ce_mean": m["source_val_ce"]["mean"],
                "source_val_accuracy_mean":
                    m["source_val_accuracy"]["mean"],
                "source_val_macro_f1_mean":
                    m["source_val_macro_f1_present_classes"]["mean"],
                "outer_test_ce_mean": m["outer_test_ce"]["mean"],
                "outer_test_accuracy_mean":
                    m["outer_test_accuracy"]["mean"],
                "outer_test_macro_f1_mean":
                    m["outer_test_macro_f1_present_classes"]["mean"],
                "outer_test_no_input_prior_ce_mean":
                    m["outer_test_no_input_prior_ce"]["mean"],
                "outer_test_no_input_prior_accuracy_mean":
                    m["outer_test_no_input_prior_accuracy"]["mean"],
                "train_coverage_mean":
                    m["train_coverage_of_split"]["mean"],
                "val_coverage_mean": m["val_coverage_of_split"]["mean"],
                "test_coverage_mean": m["test_coverage_of_split"]["mean"],
                "wall_time_sec_mean": m["wall_time_sec"]["mean"],
            })
    _write_csv(os.path.join(out_root, "summary_by_scheme_algorithm.csv"),
               flat_rows)
    SD._write_json(os.path.join(out_root, "summary_by_scheme_algorithm.json"), {
        "schema": STAGE3_SCHEMA,
        "rows": flat_rows,
    })
    # Recompute completion matrix cleanly from results on disk
    comp_rows = []
    for ds in datasets:
        ds_dir = os.path.join(out_root, ds)
        expected_folds = (sorted(int(x) for x in (
            expected_n_folds_by_dataset.get(ds, [])
            if expected_n_folds_by_dataset else [])))
        if not expected_folds:
            # infer folds from any result
            fids = set()
            if os.path.isdir(ds_dir):
                for fname in os.listdir(ds_dir):
                    if fname.startswith("fold_") and fname[5:].isdigit():
                        fids.add(int(fname[5:]))
            expected_folds = sorted(fids)
        for sid in scheme_ids:
            for alg in algorithms:
                done = []
                for fid in expected_folds:
                    rp = os.path.join(ds_dir, f"fold_{fid}", sid, alg,
                                      "results.json")
                    if os.path.exists(rp):
                        try:
                            with open(rp, encoding="utf-8") as f:
                                rr = json.load(f)
                            if rr.get("completed", False):
                                done.append(int(fid))
                        except Exception:
                            pass
                comp_rows.append({
                    "dataset": ds, "scheme": sid, "algorithm": alg,
                    "n_folds_expected": len(expected_folds),
                    "n_folds_completed": len(done),
                    "completed_folds": ",".join(str(x) for x in done),
                    "missing_folds": ",".join(
                        str(x) for x in sorted(set(expected_folds) -
                                               set(done))),
                    "completion_fraction": (
                        float(len(done) / len(expected_folds))
                        if expected_folds else None),
                })
    _write_csv(os.path.join(out_root, "completion_matrix.csv"), comp_rows)
    total_expected = sum(r["n_folds_expected"] for r in comp_rows)
    total_completed = sum(r["n_folds_completed"] for r in comp_rows)
    SD._write_json(os.path.join(out_root, "completion_matrix.json"), {
        "schema": STAGE3_SCHEMA,
        "task_version": task_version,
        "rows": comp_rows,
        "total_runs_expected": int(total_expected),
        "total_runs_completed": int(total_completed),
        "total_runs_missing": int(total_expected - total_completed),
        "all_expected_runs_complete": bool(total_expected == total_completed),
    })
    _write_csv(os.path.join(out_root, "coverage_and_exclusions.csv"),
               coverage_rows)
    SD._write_json(os.path.join(out_root, "checkpoint_index.json"), {
        "schema": "tactile_sequence_stage3_checkpoint_index/v1",
        "n_checkpoints": len(checkpoint_entries),
        "checkpoints": checkpoint_entries,
        "loader": "domainbed.stage3_controls.load_stage3_checkpoint(path, "
                  "device='cpu')",
    })
    return {
        "datasets": ds_summaries,
        "total_runs_expected": int(total_expected),
        "total_runs_completed": int(total_completed),
        "checkpoint_entries": checkpoint_entries,
    }
