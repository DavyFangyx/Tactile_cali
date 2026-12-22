"""Structure-matched component self-reconstruction encoder templates.

Implements the per-object-structure encoder templates specified by docs
01/03 of the complete-sequence protocol:

* ``SpatioTemporalEncoder`` for spatiotemporal fields ``[T, C, H, W]``:
  per-frame spatial CNN followed by temporal Conv1d + order-preserving
  pooling (the full adapted sequence of length T is consumed; temporal order
  is preserved and no block-mean compression is applied);
* ``TimeCurveEncoder`` for time curves ``[T, ...]``: temporal CNN/TCN over the
  full adapted time axis;
* ``StaticFieldEncoder`` for static fields / event maps ``[C, H, W]``: small
  spatial CNN;
* ``LowDimEncoder`` for low-dimensional vectors/scalars: direct identity
  retention of the flattened vector as the main reference (no learned
  compression; an optional MLP compression path exists separately).

All encoders are trained by source-domain self-reconstruction only.  Labels
and identities are never passed to the encoder fitting or checkpoint
selection.  Continuous losses use MSE in source-train standardized units;
binary components use BCE-with-logits.  Encoder checkpoint selection uses the
common source-validation subset reconstruction loss after freeze; decoders
reconstruct the full component tensor (including all spatial cells/time
steps).  Physical reconstruction metrics are computed in the original
component units on the valid support.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPRESENTATION_VERSION_LEGACY = "legacy_global_latent_8_v0"
REPRESENTATION_VERSION_PER_TIMESTEP_128_V1 = "per_timestep_128_v1"

# New representation version (docs 03 §2.1-§2.3):
# 128 channels *per time step*, residual TCN over the full T=1024 axis,
# time-aligned decoder, source-val early stopping (max 200 full epochs).
PER_TIMESTEP_128_V1_ENCODER_CONFIG = {
    "representation_version": REPRESENTATION_VERSION_PER_TIMESTEP_128_V1,
    "analysis_view": "ordered_flatten",
    "feature_channels": 128,
    "spatial_channels_1": 32,
    "spatial_channels_2": 64,
    "spatial_kernel": 3,
    "spatial_preserve_positions": True,
    "spatial_forced_pool": None,
    "temporal_channels": 128,
    "temporal_num_blocks": 6,
    "temporal_kernel": 5,
    "temporal_dilations": [1, 2, 4, 8, 16, 32],
    "temporal_convs_per_block": 2,
    "temporal_stride": 1,
    "temporal_preserve_length": True,
    "decoder_hidden": 64,
    "decoder_kernel": 3,
    "decoder_time_stride": 1,
    "lowdim_mode": "identity_retain",
    "loss_continuous": "mse",
    "loss_binary": "bce_with_logits",
    "optimizer": "adamw",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 16,
    "max_epochs": 200,
    "max_steps_per_epoch": 0,
    "early_stop_patience": 20,
    "grad_clip": 5.0,
    "seed": 0,
    "selection_metric": "source_val_reconstruction_loss",
    "normalization": "source_train_global_scalar_mean_std",
    "numerical_preprocess": (
        "fixed reversible source-train scalar mean/std; no per-instance or "
        "per-timestep standardization"),
    "normalize_per_instance_or_time": False,
    "internal_normalization": "GroupNorm",
    "internal_normalization_scope": "encoder_decoder_internal_layer_only",
    "internal_normalization_is_stage2_explicit_scale_removal": False,
    "labels_used_for_encoder_fit": False,
    "seed_for_fit": 0,
}

# Registered internal normalization of the network itself.  This is a layer
# inside the encoder/decoder, NOT an input preprocessing step and NOT the
# Stage-2 explicit decoupling / scale-removal treatment (z-score, N_s, N_L,
# N_static_total ...).
INTERNAL_NORMALIZATION_REGISTRATION = {
    "module_type": "torch.nn.GroupNorm",
    "groups_rule": (
        "_group_norm(channels, max_groups=8): groups = min(8, channels) then "
        "decrement until channels % groups == 0 (>=1); affine weight+bias "
        "learnable"),
    "where_used": [
        "SpatioTemporalEncoder128 spatial CNN (after each Conv2d)",
        "SpatioTemporalEncoder128 residual TCN blocks (norm1/norm2 after each "
        "Conv1d)",
        "SpatioTemporalEncoder128 decoder Conv1d head",
        "TimeCurveEncoder128 residual TCN blocks and decoder Conv1d head",
        "StaticFieldEncoder128 spatial CNN and decoder Conv2d",
    ],
    "role": (
        "internal per-sample, per-layer activation normalization inside the "
        "encoder/decoder network only; no input data is modified"),
    "is_input_preprocessing": False,
    "is_stage2_explicit_scale_removal": False,
    "stage2_distinction_note": (
        "does not perform or replace any Stage-2 explicit decoupling/"
        "scale-removal treatment (z-score, N_s, N_L, N_static_total); input "
        "tensors are only preprocessed with the reversible source-train "
        "global scalar mean/std recorded in numerical_preprocess_reference"),
}

DEFAULT_ENCODER_CONFIG = {
    "latent_dim": 8,
    "temporal_hidden": 8,
    "temporal_hidden2": 16,
    "temporal_kernel1": 9,
    "temporal_kernel2": 5,
    "temporal_stride1": 4,
    "temporal_stride2": 2,
    "spatial_hidden": 4,
    "spatial_kernel": 3,
    "spatial_pool": 2,
    "decoder_channels": 8,
    "decoder_init_len": 16,
    "decoder_kernel": 5,
    "static_hidden": 8,
    "static_pool": 2,
    "lowdim_mode": "identity_retain",
    "lowdim_mlp_hidden": 16,
    "loss_continuous": "mse",
    "loss_binary": "bce_with_logits",
    "optimizer": "adam",
    "lr": 0.01,
    "weight_decay": 1e-4,
    "batch_size": 16,
    "max_epochs": 4,
    "max_steps_per_epoch": 12,
    "early_stop_patience": 2,
    "grad_clip": 5.0,
    "selection_metric": "source_common_val_reconstruction_loss",
    "normalization": "source_common_train_global_mean_std_scalar",
    "labels_used_for_encoder_fit": False,
}

BINARY_COMPONENT_IDS = {"mask.contact", "validity.mask"}


def representation_version_of(config: dict | None = None) -> str:
    cfg = dict(config or {})
    return str(cfg.get("representation_version",
                       REPRESENTATION_VERSION_LEGACY))


def is_per_timestep_128_v1(config: dict | None = None) -> bool:
    return representation_version_of(config) == \
        REPRESENTATION_VERSION_PER_TIMESTEP_128_V1


def merge_encoder_config(config: dict | None = None) -> dict:
    incoming = dict(config or {})
    base = (PER_TIMESTEP_128_V1_ENCODER_CONFIG
            if representation_version_of(incoming) ==
            REPRESENTATION_VERSION_PER_TIMESTEP_128_V1 else
            DEFAULT_ENCODER_CONFIG)
    out = copy.deepcopy(base)
    for k, v in incoming.items():
        out[k] = v
    return out


def per_timestep_128_v1_config(overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(PER_TIMESTEP_128_V1_ENCODER_CONFIG)
    if overrides:
        cfg.update(dict(overrides))
    return cfg


def encoder_config_hash(config: dict | None = None) -> str:
    cfg = merge_encoder_config(config)
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def squeeze_instance_axis(arr):
    """Drop the single-component sample axis ``[1, ...]`` -> ``[...]``."""
    a = np.asarray(arr)
    if a.ndim >= 1 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 0:
        a = a.reshape(1)
    return a


def infer_component_encoder_template(component_id: str, spec: dict | None,
                                     policy: str | None,
                                     input_shape) -> dict:
    spec = dict(spec or {})
    shape = tuple(int(x) for x in input_shape)
    if not shape:
        raise ValueError(f"{component_id}: empty adapted input shape")
    policy = str(policy or "")
    out_cfg = str(spec.get("output_config") or "")
    kind = str(spec.get("kind") or "continuous")
    is_binary = bool(kind == "binary" or
                     component_id in BINARY_COMPONENT_IDS)
    time_length = None
    spatial_shape = None
    flat_channels = None
    if policy in ("continuous_fft_resample", "binary_nearest_native"):
        if len(shape) == 4:
            template = "SpatioTemporalEncoder"
            time_length = int(shape[0])
            spatial_shape = [int(x) for x in shape[1:]]
            note = ("per-frame spatial CNN + temporal Conv1d order-preserving "
                    "encoder over full [T,C,H,W] input")
        elif len(shape) >= 2:
            template = "TimeCurveEncoder"
            time_length = int(shape[0])
            flat_channels = int(np.prod(shape[1:]))
            note = ("temporal CNN/TCN over full [T,...] sequence; time order "
                    "preserved")
        else:
            raise ValueError(
                f"{component_id}: time-column input shape {shape} has no "
                f"time axis")
    elif policy in ("static_or_lowdim_no_temporal_expansion",
                    "event_native_time_axis"):
        if len(shape) == 3:
            template = "StaticFieldEncoder"
            spatial_shape = [int(x) for x in shape]
            note = "small spatial CNN over static field / event map [C,H,W]"
        else:
            template = "LowDimEncoder"
            flat_channels = int(np.prod(shape)) if shape else 1
            note = ("low-dimensional vector/scalar: direct identity "
                    "retention as main reference; learned compression is "
                    "reported separately only when explicitly enabled")
    else:
        raise ValueError(
            f"{component_id}: unsupported adaptation policy {policy!r} for "
            f"encoder template")
    if template == "LowDimEncoder":
        loss_type = "none_identity_retain"
    elif is_binary:
        loss_type = "bce_with_logits"
    else:
        loss_type = "mse"
    spatial_layout = None
    if template == "SpatioTemporalEncoder":
        hh, ww = int(shape[2]), int(shape[3])
        spatial_layout = ("sensor_vector" if (hh == 1 or ww == 1) else
                          "spatial_cnn")
    elif template == "StaticFieldEncoder":
        hh, ww = int(shape[1]), int(shape[2])
        spatial_layout = ("sensor_vector" if (hh == 1 or ww == 1) else
                          "spatial_cnn")
    return {
        "component_id": component_id,
        "policy": policy,
        "output_config": out_cfg,
        "spec_kind": kind,
        "template": template,
        "input_shape": [int(x) for x in shape],
        "time_length": time_length,
        "spatial_shape": spatial_shape,
        "spatial_layout": spatial_layout,
        "flat_channels": flat_channels,
        "n_channels": (int(shape[1]) if template == "SpatioTemporalEncoder"
                       else flat_channels),
        "is_binary": bool(is_binary and template != "LowDimEncoder"),
        "loss_type": loss_type,
        "learned_compression": bool(template != "LowDimEncoder"),
        "lowdim_mode": ("identity_retain"
                        if template == "LowDimEncoder" else None),
        "preserves_temporal_order": bool(
            template in ("SpatioTemporalEncoder", "TimeCurveEncoder")),
        "temporal_encoder": bool(
            template in ("SpatioTemporalEncoder", "TimeCurveEncoder")),
        "note": note,
    }


def normalize_adapted_component_data(component_id: str, spec: dict | None,
                                     policy: str | None, X_adapted,
                                     V_adapted) -> dict:
    """Normalize one adapted component output into encoder input form.

    Invalid entries are zero-filled for storage only and are excluded from
    losses/metrics via the returned mask.  Non-finite values on valid support
    or empty valid support mark the instance unusable rather than crashing.
    """
    if X_adapted is None:
        return {"usable": False, "reason": "adapted_output_missing",
                "array": None, "mask": None, "template_info": None}
    try:
        arr = squeeze_instance_axis(X_adapted)
        arr = np.asarray(arr)
        if arr.size == 0:
            return {"usable": False, "reason": "empty_adapted_output",
                    "array": None, "mask": None, "template_info": None}
        if V_adapted is None:
            mask = None
        else:
            mask = squeeze_instance_axis(V_adapted).astype(bool)
            if mask.shape != arr.shape:
                return {
                    "usable": False,
                    "reason": (f"validity_shape_mismatch:{mask.shape}!="
                               f"{arr.shape}"),
                    "array": None, "mask": None, "template_info": None}
        template_info = infer_component_encoder_template(
            component_id, spec, policy, arr.shape)
        finite = np.isfinite(arr)
        if mask is None:
            if not bool(finite.all()):
                return {"usable": False,
                        "reason": "nonfinite_adapted_values",
                        "array": None, "mask": None,
                        "template_info": template_info}
            arr_clean = arr.astype(np.float32)
            mask_out = None
        else:
            if not bool(mask.any()):
                return {"usable": False, "reason": "no_valid_adapted_elements",
                        "array": None, "mask": None,
                        "template_info": template_info}
            if not bool(finite[mask].all()):
                return {"usable": False,
                        "reason": "nonfinite_adapted_values_in_valid_support",
                        "array": None, "mask": None,
                        "template_info": template_info}
            arr_clean = np.where(mask, arr, 0.0).astype(np.float32)
            mask_out = None if bool(mask.all()) else mask.copy()
        return {
            "usable": True,
            "reason": None,
            "array": arr_clean,
            "mask": mask_out,
            "template_info": template_info,
            "valid_fraction": (1.0 if mask is None else
                               float(mask.mean())),
            "n_valid_elements": (int(arr_clean.size) if mask is None else
                                 int(mask.sum())),
            "n_total_elements": int(arr_clean.size),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"usable": False, "reason": f"normalize_exception:{exc}",
                "array": None, "mask": None, "template_info": None}


def _group_norm(channels: int, max_groups: int = 8) -> nn.Module:
    channels = int(channels)
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class SpatioTemporalAutoencoder(nn.Module):
    def __init__(self, input_shape, latent_dim: int = 8,
                 spatial_hidden: int = 4, temporal_hidden: int = 8,
                 temporal_hidden2: int = 16, spatial_pool: int = 2,
                 temporal_kernel1: int = 9, temporal_kernel2: int = 5,
                 temporal_stride1: int = 4, temporal_stride2: int = 2,
                 decoder_channels: int = 8, decoder_init_len: int = 16,
                 decoder_kernel: int = 5, **kwargs):
        super().__init__()
        T, C, H, W = [int(x) for x in input_shape]
        self.input_shape = (T, C, H, W)
        self.T, self.C, self.H, self.W = T, C, H, W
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
        dec_ch = int(decoder_channels)
        init_len = max(1, min(int(decoder_init_len), T))
        self.dec_ch = dec_ch
        self.dec_init_len = init_len
        self.dec_fc = nn.Linear(int(latent_dim), dec_ch * init_len)
        self.dec_temporal = nn.Sequential(
            nn.Conv1d(dec_ch, dec_ch, kernel_size=int(decoder_kernel),
                      padding=int(decoder_kernel) // 2),
            _group_norm(dec_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(dec_ch, dec_ch, kernel_size=int(decoder_kernel),
                      padding=int(decoder_kernel) // 2),
            nn.ReLU(inplace=True),
        )
        self.dec_head = nn.Conv1d(dec_ch, C * H * W, kernel_size=3,
                                  padding=1)

    def encode(self, x):
        B = x.shape[0]
        frames = x.reshape(B * self.T, self.C, self.H, self.W)
        s = self.spatial(frames).reshape(B, self.T, -1)
        s = self.spatial_proj(s)
        t = s.transpose(1, 2)  # [B, hidden, T]
        t = self.temporal(t)
        pooled = torch.cat([t.mean(dim=-1), t.amax(dim=-1)], dim=1)
        return self.to_latent(pooled)

    def decode(self, z):
        B = z.shape[0]
        h = self.dec_fc(z).reshape(B, self.dec_ch, self.dec_init_len)
        h = F.interpolate(h, size=self.T, mode="linear",
                          align_corners=False)
        h = self.dec_temporal(h)
        out = self.dec_head(h)  # [B, C*H*W, T]
        out = out.transpose(1, 2).reshape(B, self.T, self.C, self.H,
                                          self.W)
        return out

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


class TimeCurveAutoencoder(nn.Module):
    def __init__(self, input_shape, latent_dim: int = 8,
                 temporal_hidden: int = 8, temporal_hidden2: int = 16,
                 temporal_kernel1: int = 9, temporal_kernel2: int = 5,
                 temporal_stride1: int = 4, temporal_stride2: int = 2,
                 decoder_channels: int = 8, decoder_init_len: int = 16,
                 decoder_kernel: int = 5, **kwargs):
        super().__init__()
        shape = tuple(int(x) for x in input_shape)
        self.input_shape = shape
        self.T = shape[0]
        self.tail_shape = shape[1:]
        self.channels = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        self.hidden = int(temporal_hidden)
        self.hidden2 = int(temporal_hidden2)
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
        dec_ch = int(decoder_channels)
        init_len = max(1, min(int(decoder_init_len), self.T))
        self.dec_ch = dec_ch
        self.dec_init_len = init_len
        self.dec_fc = nn.Linear(int(latent_dim), dec_ch * init_len)
        self.dec_temporal = nn.Sequential(
            nn.Conv1d(dec_ch, dec_ch, kernel_size=int(decoder_kernel),
                      padding=int(decoder_kernel) // 2),
            _group_norm(dec_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(dec_ch, dec_ch, kernel_size=int(decoder_kernel),
                      padding=int(decoder_kernel) // 2),
            nn.ReLU(inplace=True),
        )
        self.dec_head = nn.Conv1d(dec_ch, self.channels, kernel_size=3,
                                  padding=1)

    def encode(self, x):
        B = x.shape[0]
        xf = x.reshape(B, self.T, self.channels).transpose(1, 2)
        t = self.temporal(xf)
        pooled = torch.cat([t.mean(dim=-1), t.amax(dim=-1)], dim=1)
        return self.to_latent(pooled)

    def decode(self, z):
        B = z.shape[0]
        h = self.dec_fc(z).reshape(B, self.dec_ch, self.dec_init_len)
        h = F.interpolate(h, size=self.T, mode="linear",
                          align_corners=False)
        h = self.dec_temporal(h)
        out = self.dec_head(h).transpose(1, 2)  # [B, T, channels]
        if self.tail_shape:
            return out.reshape((B, self.T) + self.tail_shape)
        return out.reshape(B, self.T)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


class StaticFieldAutoencoder(nn.Module):
    def __init__(self, input_shape, latent_dim: int = 8,
                 static_hidden: int = 8, spatial_pool: int = 2,
                 **kwargs):
        super().__init__()
        shape = tuple(int(x) for x in input_shape)
        if len(shape) != 3:
            raise ValueError(
                f"StaticFieldAutoencoder expects [C,H,W], got {shape}")
        C, H, W = shape
        self.input_shape = shape
        self.C, self.H, self.W = C, H, W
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
        self.dec_fc = nn.Linear(int(latent_dim), flat)
        self.decoder = nn.Sequential(
            nn.Conv2d(static_hidden, static_hidden, kernel_size=3,
                      padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(static_hidden, C, kernel_size=3, padding=1),
        )

    def encode(self, x):
        f = self.encoder(x).flatten(1)
        return self.to_latent(f)

    def decode(self, z):
        B = z.shape[0]
        h = self.dec_fc(z).reshape(B, -1, *self.pool_shape)
        h = self.decoder(h)
        return F.interpolate(h, size=(self.H, self.W), mode="bilinear",
                             align_corners=False)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


class LowDimMLPAutoencoder(nn.Module):
    """Optional learned low-dimensional compression (separate from main)."""

    def __init__(self, input_shape, latent_dim: int = 8,
                 lowdim_mlp_hidden: int = 16, **kwargs):
        super().__init__()
        self.input_shape = tuple(int(x) for x in input_shape)
        self.dim = int(np.prod(self.input_shape)) if self.input_shape else 1
        self.latent_dim = int(latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.dim, int(lowdim_mlp_hidden)),
            nn.ReLU(inplace=True),
            nn.Linear(int(lowdim_mlp_hidden), self.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, int(lowdim_mlp_hidden)),
            nn.ReLU(inplace=True),
            nn.Linear(int(lowdim_mlp_hidden), self.dim),
        )

    def encode(self, x):
        return self.encoder(x.reshape(x.shape[0], -1))

    def decode(self, z):
        out = self.decoder(z)
        return out.reshape((z.shape[0],) + self.input_shape)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


# ---------------------------------------------------------------------------
# per_timestep_128_v1 encoders/decoders
# ---------------------------------------------------------------------------
class _TCNResidualBlock(nn.Module):
    """Two-conv residual TCN block, stride=1, length preserving."""

    def __init__(self, channels: int, kernel_size: int = 5,
                 dilation: int = 1):
        super().__init__()
        channels = int(channels)
        kernel_size = int(kernel_size)
        dilation = int(dilation)
        if kernel_size % 2 == 0:
            raise ValueError("TCN kernel_size must be odd for same-length "
                             "padding")
        padding = dilation * (kernel_size - 1) // 2
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size,
                               stride=1, padding=padding, dilation=dilation)
        self.norm1 = _group_norm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size,
                               stride=1, padding=padding, dilation=dilation)
        self.norm2 = _group_norm(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.act(self.norm1(self.conv1(x)))
        h = self.act(self.norm2(self.conv2(h)))
        return self.act(x + h)


class _ResidualTCN(nn.Module):
    def __init__(self, channels: int = 128, num_blocks: int = 6,
                 kernel_size: int = 5,
                 dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        dilations = [int(d) for d in dilations]
        if len(dilations) != int(num_blocks):
            dilations = dilations[:int(num_blocks)]
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)
        self.kernel_size = int(kernel_size)
        self.dilations = dilations
        self.blocks = nn.ModuleList([
            _TCNResidualBlock(self.channels, kernel_size=self.kernel_size,
                              dilation=d) for d in dilations])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


def _cfg_val(cfg, key, default=None):
    return cfg.get(key, default)


class SpatioTemporalEncoder128(nn.Module):
    """[B,T,C,H,W] -> per-frame spatial/vector adapter -> residual TCN
    -> Z [B,T,128]; time-aligned decoder back to [B,T,C,H,W]."""

    def __init__(self, input_shape, **kwargs):
        super().__init__()
        cfg = merge_encoder_config(kwargs)
        T, C, H, W = [int(x) for x in input_shape]
        self.input_shape = (T, C, H, W)
        self.T, self.C, self.H, self.W = T, C, H, W
        self.feature_channels = int(_cfg_val(cfg, "feature_channels", 128))
        self.spatial_channels_1 = int(
            _cfg_val(cfg, "spatial_channels_1", 32))
        self.spatial_channels_2 = int(
            _cfg_val(cfg, "spatial_channels_2", 64))
        self.decoder_hidden = int(_cfg_val(cfg, "decoder_hidden", 64))
        self.temporal_channels = int(
            _cfg_val(cfg, "temporal_channels", 128))
        self.temporal_num_blocks = int(
            _cfg_val(cfg, "temporal_num_blocks", 6))
        self.temporal_kernel = int(_cfg_val(cfg, "temporal_kernel", 5))
        self.temporal_dilations = [int(d) for d in _cfg_val(
            cfg, "temporal_dilations", [1, 2, 4, 8, 16, 32])]
        self.temporal_stride = int(_cfg_val(cfg, "temporal_stride", 1))
        if self.temporal_stride != 1:
            raise ValueError("per_timestep_128_v1 temporal stride must be 1")
        self.spatial_layout = ("sensor_vector" if (H == 1 or W == 1)
                               else "spatial_cnn")
        k = int(_cfg_val(cfg, "spatial_kernel", 3))
        pad = k // 2
        if self.spatial_layout == "spatial_cnn":
            self.spatial = nn.Sequential(
                nn.Conv2d(C, self.spatial_channels_1, kernel_size=k,
                          padding=pad),
                _group_norm(self.spatial_channels_1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.spatial_channels_1, self.spatial_channels_2,
                          kernel_size=k, padding=pad),
                _group_norm(self.spatial_channels_2),
                nn.ReLU(inplace=True),
            )
            frame_dim = self.spatial_channels_2 * H * W
        else:
            self.spatial = None
            frame_dim = C * H * W
        self.per_frame_proj = nn.Linear(frame_dim, self.feature_channels)
        self.tcn = _ResidualTCN(
            channels=self.feature_channels,
            num_blocks=self.temporal_num_blocks,
            kernel_size=self.temporal_kernel,
            dilations=self.temporal_dilations)
        self.dec_temporal = nn.Sequential(
            nn.Conv1d(self.feature_channels, self.decoder_hidden,
                      kernel_size=int(_cfg_val(cfg, "decoder_kernel", 3)),
                      stride=1,
                      padding=int(_cfg_val(cfg, "decoder_kernel", 3)) // 2),
            _group_norm(self.decoder_hidden),
            nn.ReLU(inplace=True),
        )
        self.dec_head = nn.Linear(self.decoder_hidden, C * H * W)
        self.latent_shape = [T, self.feature_channels]

    def encode(self, x):
        B = int(x.shape[0])
        frames = x.reshape(B * self.T, self.C, self.H, self.W)
        if self.spatial is not None:
            f = self.spatial(frames).reshape(B * self.T, -1)
        else:
            f = frames.reshape(B * self.T, -1)
        u = self.per_frame_proj(f).reshape(B, self.T, self.feature_channels)
        h = self.tcn(u.transpose(1, 2))
        return h.transpose(1, 2)

    def decode(self, z):
        B = int(z.shape[0])
        if tuple(z.shape[1:]) != (self.T, self.feature_channels):
            raise ValueError(
                f"decoder expects latent shape [B,{self.T},"
                f"{self.feature_channels}], got {tuple(z.shape)}")
        h = self.dec_temporal(z.transpose(1, 2))
        out = self.dec_head(h.transpose(1, 2))
        return out.reshape(B, self.T, self.C, self.H, self.W)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


class TimeCurveEncoder128(nn.Module):
    """[B,T,C_k] -> per-timestep channel projection to 128 -> residual TCN
    -> Z [B,T,128]; time-aligned decoder back to [B,T,...]."""

    def __init__(self, input_shape, **kwargs):
        super().__init__()
        cfg = merge_encoder_config(kwargs)
        shape = tuple(int(x) for x in input_shape)
        self.input_shape = shape
        self.T = shape[0]
        self.tail_shape = shape[1:]
        self.channels = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        self.feature_channels = int(_cfg_val(cfg, "feature_channels", 128))
        self.decoder_hidden = int(_cfg_val(cfg, "decoder_hidden", 64))
        self.temporal_channels = int(
            _cfg_val(cfg, "temporal_channels", 128))
        self.temporal_num_blocks = int(
            _cfg_val(cfg, "temporal_num_blocks", 6))
        self.temporal_kernel = int(_cfg_val(cfg, "temporal_kernel", 5))
        self.temporal_dilations = [int(d) for d in _cfg_val(
            cfg, "temporal_dilations", [1, 2, 4, 8, 16, 32])]
        self.temporal_stride = int(_cfg_val(cfg, "temporal_stride", 1))
        if self.temporal_stride != 1:
            raise ValueError("per_timestep_128_v1 temporal stride must be 1")
        self.channel_proj = nn.Linear(self.channels, self.feature_channels)
        self.tcn = _ResidualTCN(
            channels=self.feature_channels,
            num_blocks=self.temporal_num_blocks,
            kernel_size=self.temporal_kernel,
            dilations=self.temporal_dilations)
        self.dec_temporal = nn.Sequential(
            nn.Conv1d(self.feature_channels, self.decoder_hidden,
                      kernel_size=int(_cfg_val(cfg, "decoder_kernel", 3)),
                      stride=1,
                      padding=int(_cfg_val(cfg, "decoder_kernel", 3)) // 2),
            _group_norm(self.decoder_hidden),
            nn.ReLU(inplace=True),
        )
        self.dec_head = nn.Linear(self.decoder_hidden, self.channels)
        self.latent_shape = [self.T, self.feature_channels]

    def encode(self, x):
        B = int(x.shape[0])
        xf = x.reshape(B, self.T, self.channels)
        u = self.channel_proj(xf)
        h = self.tcn(u.transpose(1, 2))
        return h.transpose(1, 2)

    def decode(self, z):
        B = int(z.shape[0])
        if tuple(z.shape[1:]) != (self.T, self.feature_channels):
            raise ValueError(
                f"decoder expects latent shape [B,{self.T},"
                f"{self.feature_channels}], got {tuple(z.shape)}")
        h = self.dec_temporal(z.transpose(1, 2))
        out = self.dec_head(h.transpose(1, 2))
        if self.tail_shape:
            return out.reshape((B, self.T) + self.tail_shape)
        return out.reshape(B, self.T)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


class StaticFieldEncoder128(nn.Module):
    """[B,C,H,W] -> spatial/sensor CNN -> Z [B,128]; static decoder."""

    def __init__(self, input_shape, **kwargs):
        super().__init__()
        cfg = merge_encoder_config(kwargs)
        shape = tuple(int(x) for x in input_shape)
        if len(shape) != 3:
            raise ValueError(
                f"StaticFieldEncoder128 expects [C,H,W], got {shape}")
        C, H, W = shape
        self.input_shape = shape
        self.C, self.H, self.W = C, H, W
        self.feature_channels = int(_cfg_val(cfg, "feature_channels", 128))
        self.spatial_channels_1 = int(
            _cfg_val(cfg, "spatial_channels_1", 32))
        self.spatial_channels_2 = int(
            _cfg_val(cfg, "spatial_channels_2", 64))
        self.decoder_hidden = int(_cfg_val(cfg, "decoder_hidden", 64))
        self.spatial_layout = ("sensor_vector" if (H == 1 or W == 1)
                               else "spatial_cnn")
        k = int(_cfg_val(cfg, "spatial_kernel", 3))
        pad = k // 2
        if self.spatial_layout == "spatial_cnn":
            self.spatial = nn.Sequential(
                nn.Conv2d(C, self.spatial_channels_1, kernel_size=k,
                          padding=pad),
                _group_norm(self.spatial_channels_1),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.spatial_channels_1, self.spatial_channels_2,
                          kernel_size=k, padding=pad),
                _group_norm(self.spatial_channels_2),
                nn.ReLU(inplace=True),
            )
            flat = self.spatial_channels_2 * H * W
            self.to_latent = nn.Linear(flat, self.feature_channels)
            self.dec_fc = nn.Linear(self.feature_channels,
                                    self.decoder_hidden * H * W)
            self.dec_spatial = nn.Sequential(
                nn.Conv2d(self.decoder_hidden, self.decoder_hidden,
                          kernel_size=k, padding=pad),
                _group_norm(self.decoder_hidden),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.decoder_hidden, C, kernel_size=k, padding=pad),
            )
        else:
            self.spatial = None
            self.to_latent = nn.Linear(C * H * W, self.feature_channels)
            self.dec_fc = nn.Linear(self.feature_channels,
                                    self.decoder_hidden)
            self.dec_out = nn.Linear(self.decoder_hidden, C * H * W)
            self.dec_spatial = None
        self.latent_shape = [self.feature_channels]

    def encode(self, x):
        B = int(x.shape[0])
        if self.spatial is not None:
            f = self.spatial(x).reshape(B, -1)
        else:
            f = x.reshape(B, -1)
        return self.to_latent(f)

    def decode(self, z):
        B = int(z.shape[0])
        if tuple(z.shape[1:]) != (self.feature_channels,):
            raise ValueError(
                f"decoder expects latent shape [B,{self.feature_channels}], "
                f"got {tuple(z.shape)}")
        if self.spatial is not None:
            h = self.dec_fc(z).reshape(B, self.decoder_hidden, self.H,
                                       self.W)
            return self.dec_spatial(h)
        h = torch.relu(self.dec_fc(z))
        return self.dec_out(h).reshape(B, self.C, self.H, self.W)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


class LowDimIdentityEncoderV1(nn.Module):
    """Identity retention reference (no learned parameters)."""

    def __init__(self, input_shape, **kwargs):
        super().__init__()
        self.input_shape = tuple(int(x) for x in input_shape)
        self.dim = int(np.prod(self.input_shape)) if self.input_shape else 1
        self.feature_channels = self.dim
        self.latent_shape = [self.dim]

    def encode(self, x):
        return x.reshape(int(x.shape[0]), -1)

    def decode(self, z):
        return z.reshape((int(z.shape[0]),) + self.input_shape)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


def ordered_flatten_latent(z, template: str) -> np.ndarray:
    """analysis_view=ordered_flatten: fixed time-major / channel order."""
    arr = np.asarray(z)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr.reshape(int(arr.shape[0]), -1)


def expected_latent_shape(template: str, input_shape,
                          feature_channels: int = 128):
    shape = tuple(int(x) for x in input_shape)
    if template in ("SpatioTemporalEncoder", "TimeCurveEncoder"):
        return [int(shape[0]), int(feature_channels)]
    if template == "StaticFieldEncoder":
        return [int(feature_channels)]
    if template == "LowDimEncoder":
        return [int(np.prod(shape)) if shape else 1]
    return None


def build_encoder_model(template: str, input_shape, config: dict,
                        representation_version: str | None = None):
    ver = (representation_version if representation_version is not None
           else representation_version_of(config))
    if ver == REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
        cfg = merge_encoder_config(config)
        if template == "SpatioTemporalEncoder":
            return SpatioTemporalEncoder128(input_shape, **cfg)
        if template == "TimeCurveEncoder":
            return TimeCurveEncoder128(input_shape, **cfg)
        if template == "StaticFieldEncoder":
            return StaticFieldEncoder128(input_shape, **cfg)
        if template == "LowDimEncoder":
            return None
        raise ValueError(f"unknown encoder template {template!r}")
    if template == "SpatioTemporalEncoder":
        return SpatioTemporalAutoencoder(input_shape, **merge_encoder_config(
            config))
    if template == "TimeCurveEncoder":
        return TimeCurveAutoencoder(input_shape, **merge_encoder_config(
            config))
    if template == "StaticFieldEncoder":
        return StaticFieldAutoencoder(input_shape, **merge_encoder_config(
            config))
    if template == "LowDimEncoder":
        return LowDimMLPAutoencoder(input_shape, **merge_encoder_config(
            config))
    raise ValueError(f"unknown encoder template {template!r}")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))



def _stack_arrays(arrays, input_shape):
    if isinstance(arrays, np.ndarray):
        arr = np.asarray(arrays)
        if arr.ndim == len(input_shape):
            arr = arr[None]
        if tuple(arr.shape[1:]) != tuple(input_shape):
            raise ValueError(
                f"array shape {arr.shape} incompatible with template "
                f"input_shape {tuple(input_shape)}")
        return arr.astype(np.float32, copy=False)
    if not arrays:
        raise ValueError("empty array list")
    out_shape = None
    for a in arrays:
        a = np.asarray(a)
        if tuple(a.shape) != tuple(input_shape):
            raise ValueError(
                f"array shape {tuple(a.shape)} != template input_shape "
                f"{tuple(input_shape)}")
        if out_shape is None:
            out_shape = tuple(a.shape)
    return np.stack([np.asarray(a, dtype=np.float32) for a in arrays],
                    axis=0)


def _stack_masks(masks, n, input_shape):
    if masks is None:
        return None
    if not isinstance(masks, (list, tuple)):
        # maybe stacked mask array matching arrays
        m = np.asarray(masks, dtype=bool)
        if m.ndim == len(input_shape):
            m = m[None]
        if m.shape != (n,) + tuple(input_shape):
            raise ValueError(
                f"mask shape {m.shape} != {(n,) + tuple(input_shape)}")
        return None if bool(m.all()) else m
    if len(masks) != n:
        raise ValueError(f"mask count {len(masks)} != array count {n}")
    if all(m is None for m in masks):
        return None
    out = np.ones((n,) + tuple(input_shape), dtype=bool)
    for i, m in enumerate(masks):
        if m is None:
            continue
        mm = np.asarray(m, dtype=bool)
        if tuple(mm.shape) != tuple(input_shape):
            raise ValueError(
                f"mask[{i}] shape {tuple(mm.shape)} != {tuple(input_shape)}")
        out[i] = mm
    return None if bool(out.all()) else out


def _recon_loss_tensor(rec, target, mask, is_binary):
    if is_binary:
        per = F.binary_cross_entropy_with_logits(
            rec, target, reduction="none")
    else:
        per = (rec - target) ** 2
    if mask is None:
        return per.mean()
    m = mask.to(per.dtype)
    denom = m.sum().clamp_min(1.0)
    return (per * m).sum() / denom


def _eval_loss(model, x_np, y_np, mask_np, is_binary, device,
               batch_size=16):
    model.eval()
    total = 0.0
    total_norm = 0.0
    n = int(x_np.shape[0])
    with torch.no_grad():
        for s in range(0, n, int(batch_size)):
            e = min(n, s + int(batch_size))
            xb = torch.as_tensor(x_np[s:e], dtype=torch.float32,
                                 device=device)
            yb = torch.as_tensor(y_np[s:e], dtype=torch.float32,
                                 device=device)
            mb = (None if mask_np is None else
                  torch.as_tensor(mask_np[s:e], dtype=torch.bool,
                                  device=device))
            _, rec = model(xb)
            if is_binary:
                per = F.binary_cross_entropy_with_logits(
                    rec, yb, reduction="none")
            else:
                per = (rec - yb) ** 2
            if mb is None:
                denom = float(per.numel())
                total += float(per.sum().item())
                total_norm += denom
            else:
                m = mb.to(per.dtype)
                denom = float(m.sum().item())
                total += float((per * m).sum().item())
                total_norm += denom
    return (total / total_norm) if total_norm > 0 else None


def _physical_reconstruction_metrics(pred, logits, target, mask,
                                     is_binary, identity=False):
    target = np.asarray(target, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if mask is None:
        valid = np.ones(target.shape, dtype=bool)
    else:
        valid = np.asarray(mask, dtype=bool)
    n_total = int(target.size)
    n_valid = int(valid.sum())
    out = {
        "n_valid_elements": n_valid,
        "n_total_elements": n_total,
        "valid_fraction": (float(n_valid / n_total) if n_total else 0.0),
        "loss_type": ("bce_with_logits" if is_binary else
                      ("none_identity_retain" if identity else "mse")),
        "identity_retain": bool(identity),
    }
    if n_valid == 0:
        out.update({
            "mse": None, "mae": None, "rmse": None,
            "relative_l2_error": None, "bce_with_logits": None,
            "binary_mismatch_fraction": None,
        })
        return out
    diff = pred - target
    d = diff[valid]
    t = target[valid]
    mse = float(np.mean(d * d))
    mae = float(np.mean(np.abs(d)))
    rmse = float(math.sqrt(max(mse, 0.0)))
    tnorm = float(np.linalg.norm(t))
    rel = float(np.linalg.norm(d) / max(tnorm, 1e-12)) if tnorm > 0 else \
        float(np.linalg.norm(d))
    out.update({"mse": mse, "mae": mae, "rmse": rmse,
                "relative_l2_error": rel, "bce_with_logits": None,
                "binary_mismatch_fraction": None})
    if is_binary and logits is not None:
        lg = np.asarray(logits, dtype=np.float64)
        tgt = np.clip(target, 0.0, 1.0)
        # stable BCE-with-logits: max(l,0) - l*t + log(1+exp(-|l|))
        bce_elem = np.maximum(lg, 0.0) - lg * tgt + \
            np.log1p(np.exp(-np.abs(lg)))
        out["bce_with_logits"] = float(np.mean(bce_elem[valid]))
        out["binary_mismatch_fraction"] = float(np.mean(
            ((pred > 0.5) != (target > 0.5))[valid]))
    return out


def fit_train_mean_baseline(train_x, train_mask, input_shape):
    """Per-element valid train mean baseline (docs 03 §2.4).

    ``train_x`` is stacked ``[N, *input_shape]``; invalid entries are
    excluded via ``train_mask`` (None -> all valid).  Positions with no valid
    training observation get ``mean = nan`` and ``valid_count = 0``.
    """
    x = np.asarray(train_x, dtype=np.float64)
    shape = tuple(int(v) for v in input_shape)
    if tuple(x.shape[1:]) != shape:
        x = x.reshape((x.shape[0],) + shape)
    n = int(x.shape[0])
    mask_arr = _stack_masks(train_mask, n, shape)
    if mask_arr is None:
        valid = np.ones(x.shape, dtype=bool)
    else:
        valid = np.asarray(mask_arr, dtype=bool)
        if tuple(valid.shape) != tuple(x.shape):
            valid = valid.reshape(x.shape)
    xf = x.reshape(n, -1)
    vf = valid.reshape(n, -1)
    counts = vf.sum(axis=0).astype(np.float64)
    sums = np.where(vf, xf, 0.0).sum(axis=0, dtype=np.float64)
    mean = np.where(counts > 0, sums / np.maximum(counts, 1.0), np.nan)
    return {
        "mean": mean,
        "valid_count": counts,
        "shape": [int(s) for s in shape],
        "fitted_on": "source_train_only",
        "definition": ("per-element train valid mean "
                       "mu_j = sum_n V_nj X_nj / sum_n V_nj"),
    }


def _self_recovery_stats(pred, target, mask, baseline, is_binary=False,
                         logits=None, identity=False):
    """Physical reconstruction metrics + train-mean-baseline S.

    S = 1 - MSE_V(pred, target) / MSE_V(mu_train, target).  Negative S is
    kept.  Zero baseline or empty support -> S None with explicit status.
    """
    base = _physical_reconstruction_metrics(
        pred, logits, target, mask, is_binary, identity=identity)
    target = np.asarray(target, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    n = int(target.shape[0])
    tgt_flat = target.reshape(n, -1)
    pred_flat = pred.reshape(n, -1)
    if mask is None:
        valid = np.ones(tgt_flat.shape, dtype=bool)
    else:
        valid = np.asarray(mask, dtype=bool).reshape(n, -1)
    base_mean = None
    base_count = None
    if baseline is not None:
        base_mean = np.asarray(baseline.get("mean"), dtype=np.float64)
        base_count = np.asarray(baseline.get("valid_count"),
                                dtype=np.float64)
    if base_mean is None or base_mean.shape[0] != tgt_flat.shape[1]:
        base.update({
            "train_mean_baseline_mse": None,
            "self_recovery_S": None,
            "self_recovery_status": "not_estimable",
            "self_recovery_reason": "baseline_missing_or_shape_mismatch",
            "baseline_source": "source_train_only",
        })
        return base
    usable_col = (base_count > 0) & np.isfinite(base_mean)
    usable = valid & usable_col[None, :]
    n_usable = int(usable.sum())
    if n_usable == 0:
        base.update({
            "train_mean_baseline_mse": None,
            "self_recovery_S": None,
            "self_recovery_status": "not_estimable",
            "self_recovery_reason": "no_valid_elements_with_train_mean",
            "baseline_source": "source_train_only",
        })
        return base
    diff = pred_flat - tgt_flat
    mse = float(np.mean((diff ** 2)[usable]))
    mae = float(np.mean(np.abs(diff)[usable]))
    tnorm = float(np.linalg.norm(tgt_flat[usable]))
    rel = (float(np.linalg.norm(diff[usable]) / tnorm)
           if tnorm > 0 else float(np.linalg.norm(diff[usable])))
    base_diff = base_mean[None, :] - tgt_flat
    base_mse = float(np.mean((base_diff ** 2)[usable]))
    if not np.isfinite(base_mse) or base_mse <= 1e-30:
        status, reason, s_val = (
            "not_estimable", "zero_train_mean_baseline_mse", None)
    else:
        s_val = float(1.0 - mse / base_mse)
        status, reason = "ok", None
    base.update({
        "mse": mse,
        "mae": mae,
        "relative_l2_error": rel,
        "train_mean_baseline_mse": (base_mse if np.isfinite(base_mse)
                                    else None),
        "self_recovery_S": s_val,
        "self_recovery_status": status,
        "self_recovery_reason": reason,
        "baseline_source": "source_train_only",
        "baseline_uses_train_stats_only": True,
        "s_definition": ("S = 1 - MSE_V(pred,target)/MSE_V(mu_train,target); "
                         "negative values kept; not R^2"),
    })
    return base


def _effective_rank_from_features(X_flat):
    """Entropy effective rank of centered feature matrix via sample Gram."""
    X = np.asarray(X_flat, dtype=np.float64)
    n = int(X.shape[0])
    if n < 2:
        return {"effective_rank": 0.0, "numerical_rank": 0,
                "top_eigenvalue_fraction": None, "status": "insufficient"}
    Xc = X - X.mean(axis=0, keepdims=True)
    if not np.isfinite(Xc).all():
        return {"effective_rank": None, "numerical_rank": None,
                "top_eigenvalue_fraction": None, "status": "nonfinite"}
    if float(np.max(np.abs(Xc))) <= 1e-15:
        return {"effective_rank": 0.0, "numerical_rank": 0,
                "top_eigenvalue_fraction": None, "status": "constant"}
    # Sample Gram [n,n] is equivalent to full SVD for nonzero spectrum.
    Xc32 = Xc.astype(np.float32)
    G = (Xc32 @ Xc32.T).astype(np.float64)
    G = 0.5 * (G + G.T)
    ev = np.linalg.eigvalsh(G)
    ev = np.maximum(ev, 0.0)
    total = float(ev.sum())
    if total <= 0:
        return {"effective_rank": 0.0, "numerical_rank": 0,
                "top_eigenvalue_fraction": None, "status": "constant"}
    p = ev / total
    nz = p[p > 0]
    erank = float(np.exp(-float(np.sum(nz * np.log(nz)))))
    max_ev = float(ev.max())
    num_rank = int(np.sum(ev > max_ev * 1e-12))
    return {
        "effective_rank": erank,
        "numerical_rank": num_rank,
        "top_eigenvalue_fraction": float(max_ev / total),
        "participation_ratio": float(total * total /
                                     float(np.sum(ev * ev)))
        if float(np.sum(ev * ev)) > 0 else None,
        "status": "ok",
    }


def representation_diagnostics(Z_native, template: str,
                               split: str | None = None) -> dict:
    """Sample-between / within-sequence variance, distances, effective rank."""
    Z = np.asarray(Z_native, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    n = int(Z.shape[0])
    is_time = bool(template in ("SpatioTemporalEncoder",
                                "TimeCurveEncoder") and Z.ndim == 3)
    out = {
        "split": split,
        "n_samples": n,
        "latent_shape": [int(x) for x in Z.shape[1:]],
        "template": template,
        "time_series": is_time,
    }
    if n < 2:
        out.update({
            "sample_variance_mean": None,
            "temporal_variance_mean": None,
            "sample_distance_mean": None,
            "effective_rank": None,
            "effective_rank_status": "insufficient",
        })
        return out
    # sample-between variance: mean over (remaining dims) of Var_n
    var_samples = np.var(Z, axis=0, ddof=0)
    out["sample_variance_mean"] = float(np.mean(var_samples))
    if is_time:
        # instance-mean representation variance (distinguishes instances even
        # if temporal variation is shared)
        inst_mean = Z.mean(axis=1)  # [n, C]
        out["sample_variance_instance_mean_mean"] = float(
            np.mean(np.var(inst_mean, axis=0, ddof=0)))
        temporal_var = np.var(Z, axis=1, ddof=0)  # [n, C]
        out["temporal_variance_mean"] = float(np.mean(temporal_var))
        out["temporal_variance_mean_over_instances"] = float(
            np.mean(temporal_var.mean(axis=1)))
        flat = Z.reshape(n, -1)
        inst_vec = inst_mean
    else:
        out["temporal_variance_mean"] = None
        flat = Z.reshape(n, -1)
        inst_vec = flat
    # mean pairwise Euclidean distance (ordered_flatten when feasible, else
    # instance-mean representation; space recorded)
    n_flat = flat.shape[1]
    if n * n_flat <= 40_000_000:
        X = flat.astype(np.float32)
        sq = np.sum(X * X, axis=1, dtype=np.float64)
        G = (X @ X.T).astype(np.float64)
        d2 = sq[:, None] + sq[None, :] - 2.0 * G
        d2 = np.maximum(d2, 0.0)
        iu = np.triu_indices(n, k=1)
        dists = np.sqrt(d2[iu])
        out["sample_distance_space"] = "ordered_flatten"
        out["sample_distance_mean"] = float(np.mean(dists)) if dists.size else None
    else:
        X = inst_vec.astype(np.float32)
        sq = np.sum(X * X, axis=1, dtype=np.float64)
        G = (X @ X.T).astype(np.float64)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * G, 0.0)
        iu = np.triu_indices(n, k=1)
        dists = np.sqrt(d2[iu])
        out["sample_distance_space"] = "instance_mean_latent"
        out["sample_distance_mean"] = float(np.mean(dists)) if dists.size else None
    er = _effective_rank_from_features(flat)
    out.update({
        "effective_rank": er.get("effective_rank"),
        "effective_rank_status": er.get("status"),
        "numerical_rank": er.get("numerical_rank"),
        "top_eigenvalue_fraction": er.get("top_eigenvalue_fraction"),
        "participation_ratio": er.get("participation_ratio"),
    })
    return out


def classify_fidelity(self_recovery: dict | None,
                      representation_variance: dict | None = None,
                      identity_retain: bool = False) -> dict:
    """Record fidelity status without inventing a numerical S threshold.

    Criterion: reconstruction strictly beats the source-train element-mean
    baseline (S > 0 definitional sign) on source val and test; negative S is
    retained and reported.
    """
    sr = dict(self_recovery or {})
    if identity_retain:
        return {
            "fidelity_status": "identity_retain",
            "fidelity_reason": (
                "low-dimensional identity retention; reconstruction is exact "
                "by construction where baseline>0"),
        }
    sv = (sr.get("val") or {}).get("self_recovery_S")
    st = (sr.get("test") or {}).get("self_recovery_S")
    str_ = (sr.get("train") or {}).get("self_recovery_S")
    reasons = []
    for split, val in (("train", str_), ("val", sv), ("test", st)):
        stt = (sr.get(split) or {}).get("self_recovery_status")
        reasons.append(f"S_{split}="
                       f"{'None' if val is None else round(float(val), 6)}"
                       f"({stt})")
    # collapse check: non-constant target? We only have representation
    # diagnostics here; zero sample variance is diagnostic, not automatic fail.
    var_s = None
    if isinstance(representation_variance, dict):
        tv = representation_variance.get("train") or representation_variance
        if isinstance(tv, dict):
            var_s = tv.get("sample_variance_mean")
    if sv is None or st is None:
        status = "partial_not_estimable" if (sv is not None or st is not None) \
            else "not_estimable"
        reason = "self-recovery baseline not estimable; " + "; ".join(reasons)
    elif sv > 0.0 and st > 0.0:
        if var_s is not None and float(var_s) <= 0.0:
            status = "collapse_suspect_zero_variance"
            reason = ("reconstruction beats baseline sign but representation "
                      "sample variance is zero; " + "; ".join(reasons))
        else:
            status = "passed_above_train_mean_baseline"
            reason = ("S_val>0 and S_test>0 versus source-train element-mean "
                      "baseline; " + "; ".join(reasons))
    else:
        status = "failed_below_train_mean_baseline"
        reason = ("self-recovery does not beat train-mean baseline on "
                  "val/test; " + "; ".join(reasons))
    return {"fidelity_status": status, "fidelity_reason": reason}


def validate_representation_record(record: dict | None, *,
                                   expected_version: str | None = None,
                                   expected_latent_shape=None,
                                   expected_analysis_view: str | None = None,
                                   expected_feature_width=None) -> dict:
    """Version/shape isolation check (reject old 8-dim vs new 128-channel mix)."""
    rec = dict(record or {})
    errors = []
    ver = rec.get("representation_version")
    if ver is None:
        ver = REPRESENTATION_VERSION_LEGACY
    if expected_version is not None and str(ver) != str(expected_version):
        errors.append(
            f"representation_version mismatch: got {ver!r}, expected "
            f"{expected_version!r}")
    if expected_analysis_view is not None:
        av = rec.get("analysis_view")
        if av is None:
            errors.append("analysis_view missing; expected "
                          f"{expected_analysis_view!r}")
        elif str(av) != str(expected_analysis_view):
            errors.append(
                f"analysis_view mismatch: got {av!r}, expected "
                f"{expected_analysis_view!r}")
    if expected_latent_shape is not None:
        ls = rec.get("latent_shape")
        if ls is None:
            errors.append("latent_shape missing; expected "
                          f"{list(expected_latent_shape)}")
        elif [int(x) for x in np.asarray(ls).reshape(-1).tolist()] != \
                [int(x) for x in np.asarray(
                    expected_latent_shape).reshape(-1).tolist()]:
            errors.append(
                f"latent_shape mismatch: got {ls!r}, expected "
                f"{list(expected_latent_shape)}")
    if expected_feature_width is not None:
        fw = rec.get("feature_width")
        if fw is None or int(fw) != int(expected_feature_width):
            errors.append(
                f"feature_width mismatch: got {fw!r}, expected "
                f"{expected_feature_width}")
    if str(ver) == REPRESENTATION_VERSION_PER_TIMESTEP_128_V1:
        required = ("encoder_template", "input_shape", "latent_shape",
                    "feature_width", "analysis_view", "target_shape",
                    "model_visible_inputs", "numerical_preprocess_reference")
        for k in required:
            if rec.get(k) in (None, ""):
                errors.append(f"missing required field {k} for {ver}")
        if rec.get("analysis_view") not in ("ordered_flatten",):
            errors.append("per_timestep_128_v1 requires "
                          "analysis_view=ordered_flatten")
    return {"valid": len(errors) == 0, "errors": errors,
            "representation_version": str(ver)}


class FittedComponentEncoder:
    """Frozen structure-matched component encoder + reconstruction metrics."""

    def __init__(self, template_info, config, device, model=None,
                 latent_dim=0, n_parameters=0, input_mean=0.0, input_std=1.0,
                 best_epoch=None, history=None, best_val_loss=None,
                 train_metrics=None, val_metrics=None, fit_seconds=None,
                 lowdim_mode=None, representation_version=None,
                 latent_shape=None, feature_width=None, analysis_view=None,
                 actual_epochs=None, actual_updates=None,
                 selection_metric=None, train_baseline=None,
                 diagnostics=None):
        self.template_info = dict(template_info)
        self.config = merge_encoder_config(config)
        self.device = str(device)
        self.model = model
        self.template = self.template_info["template"]
        self.input_shape = tuple(self.template_info["input_shape"])
        self.representation_version = (
            str(representation_version) if representation_version is not None
            else representation_version_of(self.config))
        self.analysis_view = (str(analysis_view) if analysis_view is not None
                              else self.config.get("analysis_view",
                                                   "legacy_global_latent_vector"))
        self.is_new_version = (
            self.representation_version ==
            REPRESENTATION_VERSION_PER_TIMESTEP_128_V1)
        self.time_axis = bool(self.template_info.get("time_axis",
                             self.template in ("SpatioTemporalEncoder",
                                               "TimeCurveEncoder")))
        self.latent_dim = int(latent_dim)
        self.latent_shape = (list(latent_shape) if latent_shape is not None
                             else self._default_latent_shape())
        self.feature_width = (
            int(feature_width) if feature_width is not None
            else (int(self.config.get("feature_channels", 128))
                  if self.is_new_version and self.template != "LowDimEncoder"
                  else int(self.latent_dim)))
        self.n_parameters = int(n_parameters)
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)
        self.best_epoch = best_epoch
        self.history = list(history or [])
        self.best_val_loss = best_val_loss
        self.train_metrics = dict(train_metrics or {})
        self.val_metrics = dict(val_metrics or {})
        self.fit_seconds = fit_seconds
        self.is_binary = bool(self.template_info.get("is_binary", False))
        self.loss_type = self.template_info.get("loss_type", "mse")
        self.identity_retain = bool(
            self.template == "LowDimEncoder" and
            self.lowdim_mode() == "identity_retain")
        self.learned_compression = bool(
            not self.identity_retain)
        self.actual_epochs = (int(actual_epochs) if actual_epochs is not None
                              else len(self.history))
        self.actual_updates = (int(actual_updates) if actual_updates is not None
                               else int(sum(int(h.get("steps", 0))
                                            for h in self.history)))
        self.selection_metric = (
            str(selection_metric) if selection_metric is not None
            else str(self.config.get("selection_metric",
                                     "source_val_reconstruction_loss")))
        self.train_baseline = train_baseline
        self.diagnostics = dict(diagnostics or {})
        self.self_reconstruction = {}
        self.fidelity_status = None
        self.fidelity_reason = None

    def _default_latent_shape(self):
        if self.is_new_version:
            return expected_latent_shape(
                self.template, self.input_shape,
                int(self.config.get("feature_channels", 128))) or [
                int(self.latent_dim)]
        return [int(self.latent_dim)] if self.latent_dim > 0 else None

    def lowdim_mode(self):
        if self.template != "LowDimEncoder":
            return None
        return self.config.get("lowdim_mode", "identity_retain")

    def _requires_grad_model(self):
        return self.model is not None and not self.identity_retain

    def _standardize_input(self, x):
        return (x - self.input_mean) / self.input_std

    def encode_latent_batch(self, arrays) -> np.ndarray:
        """Return native latent Z: [B,T,128], [B,128], [B,d_k] or old [B,d]."""
        x = _stack_arrays(arrays, self.input_shape)
        n = int(x.shape[0])
        if self.template == "LowDimEncoder" and self.identity_retain:
            return x.reshape(n, -1).astype(np.float32)
        if self.model is None:
            raise RuntimeError("encoder model is unavailable")
        zs = []
        bs = int(self.config.get("batch_size", 16))
        self.model.eval()
        with torch.no_grad():
            for s in range(0, n, max(1, bs)):
                e = min(n, s + max(1, bs))
                xb = self._standardize_input(x[s:e])
                tb = torch.as_tensor(xb, dtype=torch.float32,
                                     device=self.device)
                zb = self.model.encode(tb)
                zs.append(zb.detach().cpu().numpy())
        if not zs:
            if self.is_new_version and self.latent_shape:
                return np.zeros((0,) + tuple(self.latent_shape),
                                dtype=np.float32)
            return np.zeros((0, self.latent_dim), dtype=np.float32)
        return np.concatenate(zs, axis=0).astype(np.float32)

    def flatten_latent(self, z_native) -> np.ndarray:
        if self.is_new_version:
            return ordered_flatten_latent(z_native, self.template)
        arr = np.asarray(z_native)
        return arr.reshape(int(arr.shape[0]), -1) if arr.ndim > 2 else arr

    def unflatten_latent(self, z_flat) -> np.ndarray:
        arr = np.asarray(z_flat)
        if self.is_new_version and self.latent_shape:
            return arr.reshape((int(arr.shape[0]),) + tuple(self.latent_shape))
        return arr

    def encode_batch(self, arrays) -> np.ndarray:
        """Return analysis-view features.

        For ``per_timestep_128_v1`` this is ``analysis_view=ordered_flatten``:
        time series ``[B,T*128]``, static ``[B,128]``, lowdim ``[B,d_k]``.
        Legacy representation keeps its global latent ``[B,latent_dim]``.
        """
        return self.flatten_latent(self.encode_latent_batch(arrays))

    def reconstruct_batch(self, arrays):
        """Return (pred_original_units, logits_or_None)."""
        x = _stack_arrays(arrays, self.input_shape)
        n = int(x.shape[0])
        if self.template == "LowDimEncoder" and self.identity_retain:
            return x.copy(), None
        if self.model is None:
            raise RuntimeError("encoder model is unavailable")
        preds = []
        logits_out = []
        bs = max(1, int(self.config.get("batch_size", 16)))
        self.model.eval()
        with torch.no_grad():
            for s in range(0, n, bs):
                e = min(n, s + bs)
                xb = self._standardize_input(x[s:e])
                tb = torch.as_tensor(xb, dtype=torch.float32,
                                     device=self.device)
                zb = self.model.encode(tb)
                out = self.model.decode(zb)
                out_np = out.detach().cpu().numpy()
                if self.is_binary:
                    logits_out.append(out_np)
                    pred = 1.0 / (1.0 + np.exp(-np.clip(out_np, -40.0,
                                                        40.0)))
                    preds.append(pred)
                else:
                    preds.append(out_np * self.input_std + self.input_mean)
        pred_arr = np.concatenate(preds, axis=0).astype(np.float32)
        logits_arr = (np.concatenate(logits_out, axis=0).astype(np.float32)
                      if self.is_binary else None)
        return pred_arr, logits_arr

    def reconstruction_metrics(self, arrays, masks=None, baseline=None) -> dict:
        x = _stack_arrays(arrays, self.input_shape)
        mask = _stack_masks(masks, int(x.shape[0]), self.input_shape)
        pred, logits = self.reconstruct_batch(x)
        if baseline is None:
            baseline = self.train_baseline
        return _self_recovery_stats(
            pred, target=x, mask=mask, baseline=baseline,
            is_binary=self.is_binary, logits=logits,
            identity=(self.template == "LowDimEncoder" and
                      self.identity_retain))

    def representation_diagnostics(self, arrays, split=None) -> dict:
        z = self.encode_latent_batch(arrays)
        if self.is_new_version:
            z = self.unflatten_latent(z)
        elif self.template in ("SpatioTemporalEncoder", "TimeCurveEncoder"):
            z = np.asarray(z)
        return representation_diagnostics(z, self.template, split=split)

    def summary(self) -> dict:
        cfg = dict(self.config)
        base = {
            "template": self.template,
            "encoder_template": self.template,
            "template_info": dict(self.template_info),
            "input_shape": [int(x) for x in self.input_shape],
            "target_shape": [int(x) for x in self.input_shape],
            "latent_dim": int(self.latent_dim),
            "latent_shape": (list(self.latent_shape)
                             if self.latent_shape is not None else None),
            "feature_width": int(self.feature_width),
            "time_axis": bool(self.time_axis),
            "analysis_view": self.analysis_view,
            "representation_version": self.representation_version,
            "model_visible_inputs": {
                "input_tensor": "adapted_object_tensor_only",
                "mask_passed_to_model": False,
                "declared_conditions": [],
                "labels_visible": False,
                "identity_visible": False,
                "decoder_inputs": ["Z"],
            },
            "numerical_preprocess_reference": {
                "mode": cfg.get("normalization"),
                "fitted_on": "common_source_train_only",
                "mean": float(self.input_mean),
                "std": float(self.input_std),
                "reversible": True,
                "per_instance_standardization": False,
                "per_timestep_standardization": False,
                "applied_to_binary": False,
                "restore_reference": "x = z*std + mean for continuous outputs",
            },
            "n_parameters": int(self.n_parameters),
            "loss_type": self.loss_type,
            "is_binary": bool(self.is_binary),
            "learned_compression": bool(self.learned_compression),
            "lowdim_mode": self.lowdim_mode(),
            "identity_retain": bool(
                self.template == "LowDimEncoder" and
                self.lowdim_mode() == "identity_retain"),
            "preserves_temporal_order": bool(
                self.template_info.get("preserves_temporal_order", False)),
            "temporal_encoder": bool(
                self.template_info.get("temporal_encoder", False)),
            "time_length": self.template_info.get("time_length"),
            "spatial_layout": self.template_info.get("spatial_layout"),
            "input_normalization": {
                "mode": cfg.get("normalization"),
                "source": "common_source_train_only",
                "mean": float(self.input_mean),
                "std": float(self.input_std),
                "applied_to_binary": False,
            },
            "internal_normalization": dict(INTERNAL_NORMALIZATION_REGISTRATION),
            "config": cfg,
            "config_hash": encoder_config_hash(self.config),
            "optimizer": cfg.get("optimizer"),
            "learning_rate": float(cfg.get("lr", 0.0)),
            "weight_decay": float(cfg.get("weight_decay", 0.0)),
            "batch_size": int(cfg.get("batch_size", 16)),
            "max_epochs": int(cfg.get("max_epochs", 0)),
            "actual_epochs": int(self.actual_epochs),
            "actual_updates": int(self.actual_updates),
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "selection_metric": self.selection_metric,
            "self_reconstruction_train": self.self_reconstruction.get(
                "train", self.train_metrics),
            "self_reconstruction_val": self.self_reconstruction.get(
                "val", self.val_metrics),
            "self_reconstruction_test": self.self_reconstruction.get("test"),
            "representation_variance": self.diagnostics,
            "effective_rank": {
                split: (d.get("effective_rank") if isinstance(d, dict)
                        else None)
                for split, d in (self.diagnostics or {}).items()
            } if isinstance(self.diagnostics, dict) and any(
                isinstance(v, dict) for v in self.diagnostics.values())
            else (self.diagnostics.get("effective_rank")
                  if isinstance(self.diagnostics, dict) else None),
            "fidelity_status": self.fidelity_status,
            "fidelity_reason": self.fidelity_reason,
            "val_loss_history": list(self.history),
            "fit_seconds": self.fit_seconds,
            "fit_on": "common_source_train_only",
            "selection_on": "common_source_val_reconstruction_loss",
            "labels_used_for_encoder_fit": False,
            "identities_used_for_encoder_fit": False,
            "encoder_frozen_before_readout": True,
        }
        return base


def fit_component_encoder(train_arrays, train_masks, val_arrays,
                          val_masks, template_info: dict,
                          config: dict | None = None, seed: int = 0,
                          device: str = "cpu") -> FittedComponentEncoder:
    """Fit one component self-reconstruction encoder on source train only.

    Source validation is used only to select the reconstruction checkpoint
    (no labels).  ``lowdim_mode='identity_retain'`` is the main reference for
    low-dimensional vectors/scalars and requires no training.
    """
    cfg = merge_encoder_config(config)
    new_version = is_per_timestep_128_v1(cfg)
    template = template_info["template"]
    input_shape = tuple(int(x) for x in template_info["input_shape"])
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))

    train_x = _stack_arrays(train_arrays, input_shape)
    val_x = _stack_arrays(val_arrays, input_shape)
    if train_x.shape[0] == 0:
        raise ValueError("encoder training set is empty")
    if val_x.shape[0] == 0:
        raise ValueError("encoder validation set is empty")
    train_mask = _stack_masks(train_masks, int(train_x.shape[0]),
                              input_shape)
    val_mask = _stack_masks(val_masks, int(val_x.shape[0]), input_shape)
    train_baseline = fit_train_mean_baseline(train_x, train_mask, input_shape)

    is_binary = bool(template_info.get("is_binary", False))
    lowdim_mode = (cfg.get("lowdim_mode", "identity_retain")
                   if template == "LowDimEncoder" else None)
    if template == "LowDimEncoder" and lowdim_mode == "identity_retain":
        latent_dim = int(np.prod(input_shape)) if input_shape else 1
        lshape = ([latent_dim] if new_version
                  else [latent_dim])
        fitter = FittedComponentEncoder(
            template_info, cfg, device, model=None, latent_dim=latent_dim,
            n_parameters=0, input_mean=0.0, input_std=1.0,
            best_epoch=0, history=[{"epoch": 0, "skipped":
                                    "identity_retain_lowdim"}],
            best_val_loss=0.0, fit_seconds=0.0, lowdim_mode=lowdim_mode,
            representation_version=representation_version_of(cfg),
            latent_shape=lshape,
            feature_width=(latent_dim if new_version else latent_dim),
            analysis_view=(cfg.get("analysis_view", "ordered_flatten")
                           if new_version else None),
            actual_epochs=0, actual_updates=0,
            selection_metric=("none_identity_retain" if new_version
                              else None),
            train_baseline=train_baseline)
        fitter.train_metrics = fitter.reconstruction_metrics(
            train_x, train_mask, baseline=train_baseline)
        fitter.val_metrics = fitter.reconstruction_metrics(
            val_x, val_mask, baseline=train_baseline)
        fitter.self_reconstruction = {
            "train": fitter.train_metrics,
            "val": fitter.val_metrics,
        }
        if new_version:
            diags = {
                "train": representation_diagnostics(
                    train_x.reshape(train_x.shape[0], -1), "LowDimEncoder",
                    split="train"),
                "val": representation_diagnostics(
                    val_x.reshape(val_x.shape[0], -1), "LowDimEncoder",
                    split="val"),
            }
            fitter.diagnostics = diags
            fitter.self_reconstruction["test"] = None
            ff = classify_fidelity(
                {"train": fitter.train_metrics,
                 "val": fitter.val_metrics, "test": None},
                diags, identity_retain=True)
            fitter.fidelity_status = ff["fidelity_status"]
            fitter.fidelity_reason = ff["fidelity_reason"]
        return fitter

    # Source-train-only scalar standardization (binary: raw 0/1 target).
    if is_binary:
        input_mean, input_std = 0.0, 1.0
    else:
        if train_mask is None:
            vals = train_x.astype(np.float64).reshape(-1)
        else:
            vals = train_x[train_mask].astype(np.float64).reshape(-1)
        if vals.size == 0:
            raise ValueError("encoder training support has no valid values")
        if not bool(np.isfinite(vals).all()):
            raise ValueError("encoder training values contain non-finite "
                             "values on valid support")
        input_mean = float(np.mean(vals))
        raw_std = float(np.std(vals))
        input_std = raw_std if raw_std > 1e-8 else 1.0

    def _standardize(a):
        return (a.astype(np.float32) - np.float32(input_mean)) / \
            np.float32(input_std)

    train_in = _standardize(train_x)
    val_in = _standardize(val_x)
    train_tgt = train_x.astype(np.float32) if is_binary else \
        _standardize(train_x)
    val_tgt = val_x.astype(np.float32) if is_binary else \
        _standardize(val_x)

    if new_version:
        model = build_encoder_model(template, input_shape, cfg)
        if model is None:
            model = LowDimMLPAutoencoder(input_shape, **merge_encoder_config(
                {"representation_version": REPRESENTATION_VERSION_LEGACY,
                 **cfg}))
            is_binary = False
    else:
        if template == "SpatioTemporalEncoder":
            model = SpatioTemporalAutoencoder(input_shape, **cfg)
        elif template == "TimeCurveEncoder":
            model = TimeCurveAutoencoder(input_shape, **cfg)
        elif template == "StaticFieldEncoder":
            model = StaticFieldAutoencoder(input_shape, **cfg)
        elif template == "LowDimEncoder":
            model = LowDimMLPAutoencoder(input_shape, **cfg)
            is_binary = False
        else:
            raise ValueError(f"unknown encoder template {template!r}")
    model = model.to(device)
    latent_dim = (int(np.prod(input_shape)) if input_shape else 1) \
        if template == "LowDimEncoder" else int(cfg.get("latent_dim", 8))
    if new_version:
        lshape = expected_latent_shape(
            template, input_shape, int(cfg.get("feature_channels", 128)))
        feat_w = (int(np.prod(input_shape)) if template == "LowDimEncoder"
                  else int(cfg.get("feature_channels", 128)))
    else:
        lshape = [latent_dim]
        feat_w = latent_dim
    n_params = count_parameters(model)
    opt_name = str(cfg.get("optimizer", "adam")).lower()
    if opt_name in ("adamw",):
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]))
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]))
    bs = max(1, int(cfg["batch_size"]))
    max_epochs = max(1, int(cfg["max_epochs"]))
    max_steps_cfg = cfg.get("max_steps_per_epoch")
    if max_steps_cfg is None or int(max_steps_cfg) <= 0 or new_version:
        # full pass over current common training instances
        max_steps = int(math.ceil(train_x.shape[0] / float(bs)))
    else:
        max_steps = int(max_steps_cfg)
    patience = cfg.get("early_stop_patience")
    rng = np.random.RandomState(int(seed))
    t0 = time.time()
    history = []
    best_val_loss = None
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    n_train = int(train_x.shape[0])
    grad_clip = cfg.get("grad_clip")
    total_updates = 0
    actual_epochs = 0
    for ep in range(max_epochs):
        model.train()
        perm = rng.permutation(n_train)
        steps = min(max_steps, int(math.ceil(n_train / float(bs))))
        losses = []
        for st in range(steps):
            idx = perm[st * bs:(st + 1) * bs]
            if len(idx) == 0:
                continue
            xb = torch.as_tensor(train_in[idx], dtype=torch.float32,
                                 device=device)
            yb = torch.as_tensor(train_tgt[idx], dtype=torch.float32,
                                 device=device)
            mb = (None if train_mask is None else
                  torch.as_tensor(train_mask[idx], dtype=torch.bool,
                                  device=device))
            optimizer.zero_grad()
            _, rec = model(xb)
            loss = _recon_loss_tensor(rec, yb, mb, is_binary)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite reconstruction loss at epoch {ep + 1} "
                    f"step {st + 1}")
            loss.backward()
            if grad_clip is not None and float(grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               float(grad_clip))
            optimizer.step()
            losses.append(float(loss.item()))
            total_updates += 1
        actual_epochs = ep + 1
        train_loss = float(np.mean(losses)) if losses else None
        val_loss = _eval_loss(model, val_in, val_tgt, val_mask, is_binary,
                              device, batch_size=bs)
        history.append({
            "epoch": ep + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "steps": int(steps),
        })
        if val_loss is not None and np.isfinite(val_loss):
            if best_val_loss is None or val_loss < best_val_loss - 1e-12:
                best_val_loss = float(val_loss)
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()}
                best_epoch = ep + 1
                bad_epochs = 0
            else:
                bad_epochs += 1
        if patience is not None and int(patience) > 0 and \
                bad_epochs >= int(patience):
            break
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in
                               best_state.items()})
    model.eval()
    fit_seconds = float(time.time() - t0)
    fitter = FittedComponentEncoder(
        template_info, cfg, device, model=model, latent_dim=latent_dim,
        n_parameters=n_params, input_mean=input_mean, input_std=input_std,
        best_epoch=best_epoch, history=history,
        best_val_loss=best_val_loss, fit_seconds=fit_seconds,
        lowdim_mode=lowdim_mode,
        representation_version=representation_version_of(cfg),
        latent_shape=lshape, feature_width=feat_w,
        analysis_view=(cfg.get("analysis_view", "ordered_flatten")
                       if new_version else None),
        actual_epochs=actual_epochs, actual_updates=total_updates,
        selection_metric=cfg.get("selection_metric"),
        train_baseline=train_baseline)
    fitter.train_metrics = fitter.reconstruction_metrics(
        train_x, train_mask, baseline=train_baseline)
    fitter.val_metrics = fitter.reconstruction_metrics(
        val_x, val_mask, baseline=train_baseline)
    fitter.self_reconstruction = {
        "train": fitter.train_metrics,
        "val": fitter.val_metrics,
    }
    if new_version:
        diags = {
            "train": representation_diagnostics(
                fitter.encode_latent_batch(train_x), template, split="train"),
            "val": representation_diagnostics(
                fitter.encode_latent_batch(val_x), template, split="val"),
        }
        fitter.diagnostics = diags
        ff = classify_fidelity(
            {"train": fitter.train_metrics, "val": fitter.val_metrics,
             "test": None}, diags, identity_retain=False)
        fitter.fidelity_status = ff["fidelity_status"]
        fitter.fidelity_reason = ff["fidelity_reason"]
    return fitter


def flatten_recon_metrics(prefix: str, metrics: dict | None,
                          summary: dict | None = None) -> dict:
    """Flatten physical reconstruction metrics for result tables."""
    m = dict(metrics or {})
    s = dict(summary or {})
    out = {
        f"{prefix}recon_n_valid_elements": m.get("n_valid_elements"),
        f"{prefix}recon_n_total_elements": m.get("n_total_elements"),
        f"{prefix}recon_valid_fraction": m.get("valid_fraction"),
        f"{prefix}recon_mse": m.get("mse"),
        f"{prefix}recon_mae": m.get("mae"),
        f"{prefix}recon_rmse": m.get("rmse"),
        f"{prefix}recon_relative_l2_error": m.get("relative_l2_error"),
        f"{prefix}recon_bce_with_logits": m.get("bce_with_logits"),
        f"{prefix}recon_binary_mismatch_fraction":
            m.get("binary_mismatch_fraction"),
        f"{prefix}recon_loss_type": m.get("loss_type"),
        f"{prefix}encoder_template": s.get("template"),
        f"{prefix}encoder_input_shape": json.dumps(s.get("input_shape")),
        f"{prefix}encoder_latent_dim": s.get("latent_dim"),
        f"{prefix}encoder_n_parameters": s.get("n_parameters"),
        f"{prefix}encoder_learned_compression": s.get(
            "learned_compression"),
        f"{prefix}encoder_identity_retain": s.get("identity_retain"),
        f"{prefix}encoder_best_epoch": s.get("best_epoch"),
        f"{prefix}encoder_best_val_loss": s.get("best_val_loss"),
        f"{prefix}encoder_temporal_encoder": s.get("temporal_encoder"),
        f"{prefix}encoder_preserves_temporal_order": s.get(
            "preserves_temporal_order"),
        f"{prefix}encoder_time_length": s.get("time_length"),
    }
    return out
