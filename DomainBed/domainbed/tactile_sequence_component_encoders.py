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


def merge_encoder_config(config: dict | None = None) -> dict:
    out = copy.deepcopy(DEFAULT_ENCODER_CONFIG)
    if config:
        for k, v in dict(config).items():
            out[k] = v
    return out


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
    return {
        "component_id": component_id,
        "policy": policy,
        "output_config": out_cfg,
        "spec_kind": kind,
        "template": template,
        "input_shape": [int(x) for x in shape],
        "time_length": time_length,
        "spatial_shape": spatial_shape,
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


class FittedComponentEncoder:
    """Frozen structure-matched component encoder + reconstruction metrics."""

    def __init__(self, template_info, config, device, model=None,
                 latent_dim=0, n_parameters=0, input_mean=0.0, input_std=1.0,
                 best_epoch=None, history=None, best_val_loss=None,
                 train_metrics=None, val_metrics=None, fit_seconds=None,
                 lowdim_mode=None):
        self.template_info = dict(template_info)
        self.config = merge_encoder_config(config)
        self.device = str(device)
        self.model = model
        self.template = self.template_info["template"]
        self.input_shape = tuple(self.template_info["input_shape"])
        self.latent_dim = int(latent_dim)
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

    def lowdim_mode(self):
        if self.template != "LowDimEncoder":
            return None
        return self.config.get("lowdim_mode", "identity_retain")

    def _requires_grad_model(self):
        return self.model is not None and not self.identity_retain

    def _standardize_input(self, x):
        return (x - self.input_mean) / self.input_std

    def encode_batch(self, arrays) -> np.ndarray:
        x = _stack_arrays(arrays, self.input_shape)
        n = int(x.shape[0])
        if self.template == "LowDimEncoder" and self.identity_retain:
            return x.reshape(n, self.latent_dim).astype(np.float32)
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
        return np.concatenate(zs, axis=0).astype(np.float32) if zs else \
            np.zeros((0, self.latent_dim), dtype=np.float32)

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

    def reconstruction_metrics(self, arrays, masks=None) -> dict:
        x = _stack_arrays(arrays, self.input_shape)
        mask = _stack_masks(masks, int(x.shape[0]), self.input_shape)
        pred, logits = self.reconstruct_batch(x)
        return _physical_reconstruction_metrics(
            pred, logits, x, mask, self.is_binary,
            identity=(self.template == "LowDimEncoder" and
                      self.identity_retain))

    def summary(self) -> dict:
        return {
            "template": self.template,
            "template_info": dict(self.template_info),
            "input_shape": [int(x) for x in self.input_shape],
            "latent_dim": int(self.latent_dim),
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
            "input_normalization": {
                "mode": self.config.get("normalization"),
                "source": "common_source_train_only",
                "mean": float(self.input_mean),
                "std": float(self.input_std),
                "applied_to_binary": False,
            },
            "config": dict(self.config),
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "val_loss_history": list(self.history),
            "fit_seconds": self.fit_seconds,
            "fit_on": "common_source_train_only",
            "selection_on": "common_source_val_reconstruction_loss",
            "labels_used_for_encoder_fit": False,
            "identities_used_for_encoder_fit": False,
            "encoder_frozen_before_readout": True,
        }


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

    is_binary = bool(template_info.get("is_binary", False))
    lowdim_mode = (cfg.get("lowdim_mode", "identity_retain")
                   if template == "LowDimEncoder" else None)
    if template == "LowDimEncoder" and lowdim_mode == "identity_retain":
        latent_dim = int(np.prod(input_shape)) if input_shape else 1
        fitter = FittedComponentEncoder(
            template_info, cfg, device, model=None, latent_dim=latent_dim,
            n_parameters=0, input_mean=0.0, input_std=1.0,
            best_epoch=0, history=[{"epoch": 0, "skipped":
                                    "identity_retain_lowdim"}],
            best_val_loss=0.0, fit_seconds=0.0, lowdim_mode=lowdim_mode)
        fitter.train_metrics = fitter.reconstruction_metrics(
            train_x, train_mask)
        fitter.val_metrics = fitter.reconstruction_metrics(
            val_x, val_mask)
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
    latent_dim = int(cfg["latent_dim"]) if template != "LowDimEncoder" else \
        int(cfg["latent_dim"])
    n_params = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=float(cfg["lr"]),
                                 weight_decay=float(cfg["weight_decay"]))
    bs = max(1, int(cfg["batch_size"]))
    max_epochs = max(1, int(cfg["max_epochs"]))
    max_steps = int(cfg["max_steps_per_epoch"])
    if max_steps <= 0:
        max_steps = int(math.ceil(train_x.shape[0] / float(bs)))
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
        lowdim_mode=lowdim_mode)
    fitter.train_metrics = fitter.reconstruction_metrics(
        train_x, train_mask)
    fitter.val_metrics = fitter.reconstruction_metrics(
        val_x, val_mask)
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
