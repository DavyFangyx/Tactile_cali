"""Fixed-length complete-sequence baseline model and smoke training utilities.

This is a minimal, separate complete-sequence HAR entry (not the legacy 0.5 s
window classifier).  It consumes fixed-length sequences ``[B, T, C, H, W]``
adapted by the protocol (default T*=1024) together with the preserved true
duration ``D_n`` (seconds).  Duration is available to the complete-field
baseline via a learned embedding, ensuring the same source time information
is not restricted to one derived component branch.

The DomainBed algorithms are not modified; the model is a small temporal
convolutional encoder with per-frame spatial projection followed by strided
temporal convolutions and adaptive temporal pooling.  The temporal stride is
recorded in the model config as the fixed encoder sampling step for long
sequences.
"""
from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from domainbed import tactile_sequence_data as SD


def _group_norm(channels: int, max_groups: int = 8) -> nn.Module:
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class FullSequenceFeaturizer(nn.Module):
    """DomainBed-style featurizer over complete fixed-T tactile sequences."""

    def __init__(self, input_shape, feature_dim: int = 64,
                 hidden_dim: int = 32, temporal_stride: int = 8,
                 duration_dim: int = 16, use_duration: bool = True,
                 dropout: float = 0.0):
        super().__init__()
        if len(input_shape) != 4:
            raise ValueError(
                f"FullSequenceFeaturizer expects input_shape "
                f"(T,C,H,W), got {input_shape}")
        T, C, H, W = [int(x) for x in input_shape]
        self.input_shape = tuple(int(x) for x in input_shape)
        self.T, self.C, self.H, self.W = T, C, H, W
        self.n_cells = C * H * W
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.temporal_stride = int(temporal_stride)
        self.duration_dim = int(duration_dim)
        self.use_duration = bool(use_duration)
        self.dropout_p = float(dropout)
        k_t = 2 * self.temporal_stride + 1
        self.frame_proj = nn.Sequential(
            nn.Conv1d(self.n_cells, self.hidden_dim, kernel_size=1),
            _group_norm(self.hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=k_t,
                      stride=self.temporal_stride,
                      padding=self.temporal_stride),
            _group_norm(self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv1d(self.hidden_dim, self.hidden_dim * 2, kernel_size=5,
                      stride=1, padding=2),
            _group_norm(self.hidden_dim * 2),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        if self.use_duration:
            self.duration_embed = nn.Sequential(
                nn.Linear(1, self.duration_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.duration_dim, self.duration_dim),
            )
            out_in = self.hidden_dim * 2 + self.duration_dim
        else:
            self.duration_embed = None
            out_in = self.hidden_dim * 2
        self.proj = nn.Linear(out_in, self.feature_dim)
        self.drop = nn.Dropout(self.dropout_p) if self.dropout_p > 0 else None
        self.n_outputs = self.feature_dim

    def temporal_steps_for_T(self, T: int) -> int:
        # Conv1d(k=2s+1, stride=s, padding=s) output length floor((T-1)/s)+1
        return int(math.floor((int(T) - 1) / self.temporal_stride) + 1)

    def forward(self, x, duration_s=None):
        # DomainBed algorithms concatenate tensor minibatches. The last packed
        # element transports D_n; the pressure tensor itself is unchanged.
        if x.ndim == 2:
            expected = int(np.prod(self.input_shape)) + 1
            if x.shape[1] != expected:
                raise ValueError(f"packed sequence width {x.shape[1]} != {expected}")
            duration_s = x[:, -1]
            x = x[:, :-1].reshape(-1, *self.input_shape)
        if x.ndim != 5:
            raise ValueError(f"expected x [B,T,C,H,W], got {tuple(x.shape)}")
        B, T, C, H, W = x.shape
        if (C, H, W) != (self.C, self.H, self.W):
            raise ValueError(
                f"input spatial shape {(C, H, W)} != model "
                f"{(self.C, self.H, self.W)}")
        if T != self.T:
            raise ValueError(f"input T={T} != model fixed T={self.T}; "
                             f"length adaptation must happen before encoder")
        z = x.reshape(B, T, self.n_cells).transpose(1, 2)  # (B,N_cells,T)
        z = self.frame_proj(z)                             # (B,hidden,T)
        z = self.temporal(z)                               # (B,2hidden,T')
        z = self.pool(z).flatten(1)                        # (B,2hidden)
        if self.use_duration:
            if duration_s is None:
                d = torch.zeros(B, 1, dtype=z.dtype, device=z.device)
            else:
                d = torch.as_tensor(duration_s, dtype=z.dtype,
                                    device=z.device).reshape(B, 1)
            d_feat = self.duration_embed(torch.log1p(torch.clamp(d, min=0.0)))
            z = torch.cat([z, d_feat], dim=1)
        z = self.proj(z)
        if self.drop is not None:
            z = self.drop(z)
        return z


class FullSequenceClassifier(nn.Module):
    """Complete-sequence classifier: featurizer + linear class head."""

    def __init__(self, input_shape, num_classes: int,
                 feature_dim: int = 64, hidden_dim: int = 32,
                 temporal_stride: int = 8, duration_dim: int = 16,
                 use_duration: bool = True, dropout: float = 0.0):
        super().__init__()
        self.featurizer = FullSequenceFeaturizer(
            input_shape, feature_dim=feature_dim, hidden_dim=hidden_dim,
            temporal_stride=temporal_stride, duration_dim=duration_dim,
            use_duration=use_duration, dropout=dropout)
        self.num_classes = int(num_classes)
        self.classifier = nn.Linear(feature_dim, self.num_classes)
        self.n_outputs = self.num_classes

    def forward(self, x, duration_s=None):
        z = self.featurizer(x, duration_s=duration_s)
        return self.classifier(z)

    def config(self):
        f = self.featurizer
        return {
            "input_shape": list(f.input_shape),
            "num_classes": self.num_classes,
            "feature_dim": f.feature_dim,
            "hidden_dim": f.hidden_dim,
            "temporal_stride": f.temporal_stride,
            "temporal_steps_for_T": f.temporal_steps_for_T(f.T),
            "duration_dim": f.duration_dim,
            "use_duration": f.use_duration,
            "duration_transform": "log1p(duration_s) -> 2-layer MLP -> "
                                  "concatenated with pooled temporal features"
                                  if f.use_duration else None,
            "duration_accessible_to_complete_field_baseline": f.use_duration,
            "dropout": f.dropout_p,
            "frame_projection": "Conv1d(n_cells -> hidden, kernel=1, "
                                "GroupNorm, ReLU) applied per frame",
            "temporal_encoder": "Conv1d(k=2*stride+1, stride=temporal_stride,"
                                "+ GroupNorm+ReLU + Conv1d(k=5,p=2, "
                                "hidden->2*hidden)+GroupNorm+ReLU + "
                                "AdaptiveAvgPool1d(1)",
            "head": "Linear(feature_dim -> num_classes)",
            "input_raw_amplitude_preserved": True,
            "internal_normalization": "GroupNorm inside encoder only; no "
                                      "automatic input z-score/scale/neg "
                                      "clipping",
        }


def make_full_sequence_dann(input_shape, num_classes, source_subjects,
                            dataset, model_kwargs=None, hparam_overrides=None):
    """Use DomainBed DANN.update unchanged with the full-sequence backbone."""
    from domainbed import algorithms, hparams_registry

    source_subjects = tuple(str(s) for s in source_subjects)
    if len(source_subjects) < 2 or len(set(source_subjects)) != len(source_subjects):
        raise ValueError("DANN requires at least two distinct source subjects")
    hp = hparams_registry.default_hparams("DANN", dataset)
    overrides = dict(hparam_overrides or {})
    allowed = {"lambda", "lr_g", "lr_d", "weight_decay_g", "weight_decay_d",
               "d_steps_per_g_step", "grad_penalty", "beta1",
               "mlp_width", "mlp_depth", "mlp_dropout"}
    if set(overrides) - allowed:
        raise ValueError(f"Unsupported DANN hparams: {sorted(set(overrides)-allowed)}")
    hp.update(overrides)
    hp["tactile_full_sequence_shape"] = list(input_shape)
    hp["tactile_full_sequence_model"] = dict(model_kwargs or {})

    class FullSequenceDANN(algorithms.DANN):
        def __init__(self):
            super().__init__((int(np.prod(input_shape)) + 1,), num_classes,
                             len(source_subjects), hp)
            self.num_classes = int(num_classes)
            self.source_subjects = source_subjects
            self.source_domain_to_index = {
                s: i for i, s in enumerate(source_subjects)}
            self.discriminator_steps = 0
            self.generator_steps = 0

        def pack(self, x, duration_s):
            if duration_s is None:
                duration_s = x.new_zeros(len(x))
            d = torch.as_tensor(duration_s, dtype=x.dtype,
                                device=x.device).reshape(len(x), 1)
            return torch.cat([x.flatten(1), d], dim=1)

        def forward(self, x, duration_s=None):
            return self.predict(self.pack(x, duration_s))

        def update_source(self, x, y, duration_s, domains):
            domains = torch.as_tensor(domains, dtype=torch.long, device=x.device)
            if domains.shape != (len(x),) or bool(
                    ((domains < 0) | (domains >= len(self.source_subjects))).any()):
                raise ValueError("Invalid source-domain indices")
            packed = self.pack(x, duration_s)
            # Include empty source minibatches so the domain index never changes
            # when a subject is absent from a randomly sampled instance batch.
            minibatches = [(packed[domains == i], y[domains == i])
                           for i in range(len(self.source_subjects))]
            result = self.update(minibatches)
            self.discriminator_steps += int("disc_loss" in result)
            self.generator_steps += int("gen_loss" in result)
            return result

        def config(self):
            result = FullSequenceClassifier.config(self)
            result.update({
                "algorithm": "DANN",
                "alignment": "whole_full_sequence_feature_vector",
                "domain_unit": "source_subject",
                "source_subjects": list(self.source_subjects),
                "source_domain_to_index": self.source_domain_to_index,
                "target_data_used_for_adaptation": False,
                "dann_hparams": {k: self.hparams[k] for k in sorted(allowed)},
                "domainbed_update": "domainbed.algorithms.AbstractDANN.update",
            })
            return result

    return FullSequenceDANN()


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def compute_scale_statistics(input_shape, num_classes: int,
                             encoder_kwargs: dict | None = None) -> dict:
    """Analytic compute/parameter scale for a fixed-T sequence baseline."""
    T, C, H, W = [int(x) for x in input_shape]
    kw = dict(encoder_kwargs or {})
    hidden = int(kw.get("hidden_dim", 32))
    stride = int(kw.get("temporal_stride", 8))
    feature_dim = int(kw.get("feature_dim", 64))
    duration_dim = int(kw.get("duration_dim", 16))
    use_duration = bool(kw.get("use_duration", True))
    model = FullSequenceClassifier(
        input_shape, num_classes, feature_dim=feature_dim,
        hidden_dim=hidden, temporal_stride=stride,
        duration_dim=duration_dim, use_duration=use_duration)
    n_cells = C * H * W
    t_out = model.featurizer.temporal_steps_for_T(T)
    k_t = 2 * stride + 1
    # Conv1d MACs per sample = in_ch * out_ch * kernel * output_len
    macs_frame = n_cells * hidden * 1 * T
    macs_temporal1 = hidden * hidden * k_t * t_out
    macs_temporal2 = hidden * (hidden * 2) * 5 * t_out
    macs = macs_frame + macs_temporal1 + macs_temporal2
    if use_duration:
        macs += 1 * duration_dim + duration_dim * duration_dim
    return {
        "input_shape": [T, C, H, W],
        "input_elements_per_instance": int(T * C * H * W),
        "input_bytes_float32_per_instance": int(T * C * H * W * 4),
        "batch_elements_at_B8": int(8 * T * C * H * W),
        "n_cells": int(n_cells),
        "temporal_steps_after_stride": int(t_out),
        "temporal_stride_sampling_step": int(stride),
        "n_parameters": int(count_parameters(model)),
        "approx_forward_macs_per_instance": int(macs),
        "approx_forward_macs_B8": int(8 * macs),
        "encoder_config": model.config(),
    }


def weighted_cross_entropy(logits, targets, weights=None):
    """Cross-entropy where each complete instance contributes one weighted row."""
    logits = torch.as_tensor(logits)
    targets = torch.as_tensor(targets, dtype=torch.long)
    losses = F.cross_entropy(logits, targets, reduction="none")
    if weights is None:
        return losses.mean()
    w = torch.as_tensor(weights, dtype=losses.dtype, device=losses.device)
    if w.shape != losses.shape:
        raise ValueError(f"weights shape {tuple(w.shape)} != losses "
                         f"{tuple(losses.shape)}")
    if float(w.sum().item()) <= 0:
        raise ValueError("instance weights sum must be positive")
    return (losses * w).sum() / w.sum()


def classification_metrics(y_true, y_pred, class_names) -> dict:
    """Sequence-level accuracy, macro-F1 and per-class counts/coverage."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred length mismatch")
    classes = list(class_names)
    n = int(len(y_true))
    per_class = OrderedDict()
    correct_total = int((y_true == y_pred).sum()) if n else 0
    f1_present = []
    f1_all = []
    for ci, name in enumerate(classes):
        n_true = int((y_true == ci).sum())
        n_pred = int((y_pred == ci).sum())
        tp = int(((y_true == ci) & (y_pred == ci)).sum())
        fp = n_pred - tp
        fn = n_true - tp
        recall = float(tp / n_true) if n_true > 0 else None
        precision = float(tp / n_pred) if n_pred > 0 else None
        if n_true == 0 and n_pred == 0:
            f1 = None
        elif n_true == 0:
            f1 = 0.0
        elif n_pred == 0:
            f1 = 0.0
        else:
            f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 \
                else 0.0
        present = n_true > 0
        if present and f1 is not None:
            f1_present.append(float(f1))
        if f1 is not None:
            f1_all.append(float(f1))
        per_class[str(name)] = {
            "class_index": ci,
            "n_true": n_true,
            "n_pred": n_pred,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "present_in_reference": bool(present),
        }
    missing_true = [str(name) for ci, name in enumerate(classes)
                    if per_class[str(name)]["n_true"] == 0]
    coverage = {
        "n_instances": n,
        "n_classes_total": len(classes),
        "n_classes_present_in_reference": len(classes) - len(missing_true),
        "missing_reference_classes": missing_true,
        "class_coverage_fraction": (
            float(len(classes) - len(missing_true)) / len(classes)
            if classes else 0.0),
    }
    return {
        "accuracy": float(correct_total / n) if n else None,
        "macro_f1_present_classes": (
            float(np.mean(f1_present)) if f1_present else None),
        "macro_f1_all_classes_defined": (
            float(np.mean(f1_all)) if f1_all else None),
        "per_class": per_class,
        "class_coverage": coverage,
        "n_correct": correct_total,
    }


class SequenceCacheDataset(torch.utils.data.Dataset):
    """Torch dataset over a new fixed-T complete-sequence cache."""

    def __init__(self, cache: SD.SequenceCache, indices=None):
        self.cache = cache
        self.indices = (np.arange(len(cache), dtype=np.int64)
                        if indices is None else
                        np.asarray(indices, dtype=np.int64))
        self.split_groups = np.asarray([
            str(m.get("split_group", m.get("instance_id")))
            for m in (cache.instances or [])], dtype=object) \
            if cache.instances else np.asarray([
                str(x) for x in cache.meta["split_group"].tolist()],
                dtype=object)

    def __len__(self):
        return int(len(self.indices))

    def __getitem__(self, i):
        idx = int(self.indices[i])
        x = np.array(self.cache.X[idx], dtype=np.float32, copy=True)
        y = int(self.cache.meta["y"][idx])
        dur = float(self.cache.meta["duration_support_sec"][idx])
        return (torch.from_numpy(x), torch.tensor(y, dtype=torch.long),
                torch.tensor(dur, dtype=torch.float32),
                torch.tensor(idx, dtype=torch.long))


def select_balanced_subset(indices, labels, max_instances: int,
                           seed: int = 0):
    """Deterministic class-round-robin subset of complete instances."""
    indices = [int(i) for i in indices]
    labels = np.asarray(labels, dtype=np.int64)
    if max_instances is None or int(max_instances) >= len(indices):
        return sorted(indices)
    by_cls = OrderedDict()
    for i in sorted(indices):
        c = int(labels[i])
        by_cls.setdefault(c, []).append(i)
    chosen = []
    pos = 0
    while len(chosen) < int(max_instances):
        added = False
        for c in list(by_cls.keys()):
            lst = by_cls[c]
            if pos < len(lst) and len(chosen) < int(max_instances):
                chosen.append(lst[pos])
                added = True
        if not added:
            break
        pos += 1
    return sorted(chosen)


def make_model(input_shape, num_classes: int, **kwargs):
    return FullSequenceClassifier(input_shape, num_classes, **kwargs)
