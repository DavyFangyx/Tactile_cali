# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models

from domainbed.lib import wide_resnet
import copy

import timm


def remove_batch_norm_from_resnet(model):
    fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
    model.eval()

    model.conv1 = fuse(model.conv1, model.bn1)
    model.bn1 = Identity()

    for name, module in model.named_modules():
        if name.startswith("layer") and len(name) == 6:
            for b, bottleneck in enumerate(module):
                for name2, module2 in bottleneck.named_modules():
                    if name2.startswith("conv"):
                        bn_name = "bn" + name2[-1]
                        setattr(bottleneck, name2,
                                fuse(module2, getattr(bottleneck, bn_name)))
                        setattr(bottleneck, bn_name, Identity())
                if isinstance(bottleneck.downsample, torch.nn.Sequential):
                    bottleneck.downsample[0] = fuse(bottleneck.downsample[0],
                                                    bottleneck.downsample[1])
                    bottleneck.downsample[1] = Identity()
    model.train()
    return model


class Identity(nn.Module):
    """An identity layer"""
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class MLP(nn.Module):
    """Just  an MLP"""
    def __init__(self, n_inputs, n_outputs, hparams):
        super(MLP, self).__init__()
        self.input = nn.Linear(n_inputs, hparams['mlp_width'])
        self.dropout = nn.Dropout(hparams['mlp_dropout'])
        self.hiddens = nn.ModuleList([
            nn.Linear(hparams['mlp_width'], hparams['mlp_width'])
            for _ in range(hparams['mlp_depth']-2)])
        self.output = nn.Linear(hparams['mlp_width'], n_outputs)
        self.n_outputs = n_outputs
        self.activation = nn.Identity() # for URM; does not affect other algorithms

    def forward(self, x):
        x = self.input(x)
        x = self.dropout(x)
        x = F.relu(x)
        for hidden in self.hiddens:
            x = hidden(x)
            x = self.dropout(x)
            x = F.relu(x)
        x = self.output(x)
        x = self.activation(x) # for URM; does not affect other algorithms
        return x

class DinoV2(torch.nn.Module):
    """ """
    def __init__(self,input_shape, hparams):
        super(DinoV2, self).__init__()

        self.network = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        self.n_outputs =  5 * 768

        nc = input_shape[0]

        if nc != 3:
            raise RuntimeError("Inputs must have 3 channels")

        self.hparams = hparams
        self.dropout = nn.Dropout(hparams['vit_dropout'])

        if hparams["vit_attn_tune"]:
            for n,p in self.network.named_parameters():
                if 'attn' in n:
                    p.requires_grad = True
                else:
                    p.requires_grad = False


    def forward(self, x):
        x = self.network.get_intermediate_layers(x, n=4, return_class_token=True)
        linear_input = torch.cat([
            x[0][1],
            x[1][1],
            x[2][1],
            x[3][1],
            x[3][0].mean(1)
            ], dim=1)
        return self.dropout(linear_input)


class ResNet(torch.nn.Module):
    """ResNet with the softmax chopped off and the batchnorm frozen"""
    def __init__(self, input_shape, hparams):
        super(ResNet, self).__init__()
        if hparams['resnet18']:
            self.network = torchvision.models.resnet18(pretrained=True)
            self.n_outputs = 512
        else:
            self.network = torchvision.models.resnet50(pretrained=True)
            self.n_outputs = 2048

        if hparams['resnet50_augmix']:
            self.network = timm.create_model('resnet50.ram_in1k', pretrained=True)
            self.n_outputs = 2048

        # self.network = remove_batch_norm_from_resnet(self.network)

        # adapt number of channels
        nc = input_shape[0]
        if nc != 3:
            tmp = self.network.conv1.weight.data.clone()

            self.network.conv1 = nn.Conv2d(
                nc, 64, kernel_size=(7, 7),
                stride=(2, 2), padding=(3, 3), bias=False)

            for i in range(nc):
                self.network.conv1.weight.data[:, i, :, :] = tmp[:, i % 3, :, :]

        # save memory
        del self.network.fc
        self.network.fc = Identity()

        if hparams["freeze_bn"]:
            self.freeze_bn()
        self.hparams = hparams
        self.dropout = nn.Dropout(hparams['resnet_dropout'])
        self.activation = nn.Identity() # for URM; does not affect other algorithms

    def forward(self, x):
        """Encode x into a feature vector of size n_outputs."""
        return self.activation(self.dropout(self.network(x)))

    def train(self, mode=True):
        """
        Override the default train() to freeze the BN parameters
        """
        super().train(mode)
        if self.hparams["freeze_bn"]:
            self.freeze_bn()

    def freeze_bn(self):
        for m in self.network.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()


class MNIST_CNN(nn.Module):
    """
    Hand-tuned architecture for MNIST.
    Weirdness I've noticed so far with this architecture:
    - adding a linear layer after the mean-pool in features hurts
        RotatedMNIST-100 generalization severely.
    """
    n_outputs = 128

    def __init__(self, input_shape):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(input_shape[0], 64, 3, 1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 128, 3, 1, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, 1, padding=1)

        self.bn0 = nn.GroupNorm(8, 64)
        self.bn1 = nn.GroupNorm(8, 128)
        self.bn2 = nn.GroupNorm(8, 128)
        self.bn3 = nn.GroupNorm(8, 128)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.activation = nn.Identity() # for URM; does not affect other algorithms

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn0(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn1(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.bn2(x)

        x = self.conv4(x)
        x = F.relu(x)
        x = self.bn3(x)

        x = self.avgpool(x)
        x = x.view(len(x), -1)
        return self.activation(x)


class ContextNet(nn.Module):
    def __init__(self, input_shape):
        super(ContextNet, self).__init__()

        # Keep same dimensions
        padding = (5 - 1) // 2
        self.context_net = nn.Sequential(
            nn.Conv2d(input_shape[0], 64, 5, padding=padding),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 5, padding=padding),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 5, padding=padding),
        )

    def forward(self, x):
        return self.context_net(x)


def Featurizer(input_shape, hparams):
    """Auto-select an appropriate featurizer for the given input shape."""
    # Multi-component packed tactile tensor (Stage-1 component framework).
    if hparams is not None and hparams.get("tactile_component_specs") is not None:
        return ComponentFeaturizer(input_shape, hparams)
    # Tactile inputs use a 4-D window tensor (T, C, H, W); backbone is chosen
    # by hparams['tactile_backbone'] without changing DomainBed protocols.
    if len(input_shape) == 4:
        backbone = hparams.get("tactile_backbone", "moveport_cnn")
        if backbone == "mlp":
            return TactileMLP(input_shape, hparams)
        if backbone == "moveport_cnn":
            return TactileMovePortCNN(input_shape, hparams)
        if backbone == "stcnn":
            return TactileSTCNN(input_shape, hparams)
        if backbone == "tcn":
            return TactileTCN(input_shape, hparams)
        raise ValueError(f"Unknown tactile_backbone: {backbone}")
    if len(input_shape) == 1:
        return MLP(input_shape[0], hparams["mlp_width"], hparams)
    elif input_shape[1:3] == (28, 28):
        return MNIST_CNN(input_shape)
    elif input_shape[1:3] == (32, 32):
        return wide_resnet.Wide_ResNet(input_shape, 16, 2, 0.)
    elif input_shape[1:3] == (224, 224):
        if hparams["vit"]:
            if hparams["dinov2"]:
                return DinoV2(input_shape, hparams)
            else:
                raise NotImplementedError
        return ResNet(input_shape, hparams)
    else:
        raise NotImplementedError


class _TactileBase(nn.Module):
    def __init__(self, hparams):
        super().__init__()
        self.n_outputs = int(hparams.get("tactile_feature_dim", 128))
        self.activation = nn.Identity()

    def forward(self, x):
        return self.activation(self._forward(x))


class TactileMLP(_TactileBase):
    """MLP baseline over per-sensor temporal mean/std.

    Input x: (B, T, C, H, W).  Temporal statistics are computed over T, giving
    a (B, 2 * C * H * W) vector; the time axis is never flattened into the
    feature vector.
    """
    def __init__(self, input_shape, hparams):
        super().__init__(hparams)
        _, C, H, W = input_shape
        self.C, self.H, self.W = C, H, W
        flat = 2 * C * H * W
        width = int(hparams.get("tactile_mlp_width", 256))
        self.net = nn.Sequential(
            nn.Linear(flat, width), nn.ReLU(inplace=True),
            nn.Dropout(float(hparams.get("tactile_dropout", 0.0))),
            nn.Linear(width, self.n_outputs))

    def _forward(self, x):
        mean = x.mean(dim=1)
        std = x.std(dim=1, unbiased=False)
        feat = torch.cat([mean, std], dim=1).flatten(1)
        return self.net(feat)


class TactileMovePortCNN(_TactileBase):
    """MovePort-paper style 1-D CNN over per-sensor temporal mean."""
    def __init__(self, input_shape, hparams):
        super().__init__(hparams)
        import math
        _, C, H, W = input_shape
        self.n_sensors = C * H * W
        n_features = self.n_sensors
        k = max(int(math.ceil(n_features ** (1.0 / 3.0))), 1)
        s = max(int(math.ceil(k / 2.0)), 1)
        drop = 0.3

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=k, stride=1, padding="same"),
                nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=s, stride=s, padding=s // 2,
                             ceil_mode=True),
                nn.Dropout(drop))

        self.features = nn.Sequential(block(1, 32), block(32, 64),
                                      block(64, self.n_outputs))
        self.pool = nn.AdaptiveAvgPool1d(1)

    def _forward(self, x):
        # temporal mean first -> (B, N_sensors) -> 1D conv over sensor axis
        x = x.mean(dim=1).flatten(1).unsqueeze(1)  # (B, 1, N)
        z = self.features(x)
        return self.pool(z).flatten(1)


class TactileSTCNN(_TactileBase):
    """Per-frame 2-D spatial CNN over H x W followed by temporal Conv1d."""
    def __init__(self, input_shape, hparams):
        super().__init__(hparams)
        _, C, H, W = input_shape
        self.spatial = nn.Sequential(
            nn.Conv2d(C, 32, 3, padding=1), nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)))
        self.temporal = nn.Sequential(
            nn.Conv1d(64, self.n_outputs, 3, padding=1),
            nn.GroupNorm(8, self.n_outputs), nn.ReLU(inplace=True))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.C, self.H, self.W = C, H, W

    def _forward(self, x):
        # x: (B, T, C, H, W)
        B, T = x.shape[0], x.shape[1]
        x = x.reshape(B * T, self.C, self.H, self.W)
        z = self.spatial(x).reshape(B, T, -1).transpose(1, 2)  # (B, 64, T)
        z = self.temporal(z)
        return self.pool(z).flatten(1)


class TactileTCN(_TactileBase):
    """Temporal CNN over the sensor-channel axis.

    Input x: (B, T, C, H, W) -> (B, N_sensors, T) with N_sensors = C*H*W as
    Conv1d input channels; temporal 1D convs operate along T.  No sensor x
    batch flattening is used, so N_sensors=682 (MovePort) stays memory-light.
    """
    def __init__(self, input_shape, hparams):
        super().__init__(hparams)
        _, C, H, W = input_shape
        self.n_sensors = C * H * W
        self.temporal = nn.Sequential(
            nn.Conv1d(self.n_sensors, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64), nn.ReLU(inplace=True))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(64, self.n_outputs)

    def _forward(self, x):
        # x: (B, T, C, H, W)
        B = x.shape[0]
        z = x.reshape(B, x.shape[1], self.n_sensors).transpose(1, 2)  # (B,N,T)
        z = self.temporal(z)
        z = self.pool(z).flatten(1)
        return self.proj(z)


# ---------------------------------------------------------------------------
# Stage-1 structured component encoders / decoders
# ---------------------------------------------------------------------------
def _group_norm(channels, groups=4):
    g = groups if channels % groups == 0 else 1
    return nn.GroupNorm(g, channels)


def component_flat_dim(spec):
    shape = tuple(spec.get("shape", []))
    return int(np.prod(shape)) if shape else 1


def build_component_encoder(spec, latent_dim=32, hparams=None,
                            component_id=None):
    """Build encoder E_k for one component spec (see tactile_components.py)."""
    hparams = hparams or {}
    output_config = spec["output_config"]
    shape = tuple(int(x) for x in spec["shape"])
    latent_dim = int(spec.get("params", {}).get(
        "latent_dim", latent_dim))
    if output_config == "static_field":
        if len(shape) != 3:
            raise ValueError(f"static_field expects (C,H,W), got {shape}")
        return StaticFieldEncoder(shape, latent_dim)
    if output_config == "time_curve":
        if len(shape) < 2:
            raise ValueError(f"time_curve expects (T,*d), got {shape}")
        d = int(np.prod(shape[1:]))
        return TimeCurveEncoder(shape, d, latent_dim)
    if output_config == "spatiotemporal_field":
        if len(shape) != 4:
            raise ValueError(f"spatiotemporal_field expects (T,C,H,W), got {shape}")
        return SpatioTemporalEncoder(shape, latent_dim)
    if output_config == "low_dim":
        d = component_flat_dim(spec)
        enc_type = spec.get("params", {}).get(
            "encoder_type", hparams.get("tactile_lowdim_encoder", "mlp"))
        hidden = int(hparams.get("tactile_lowdim_hidden", 64))
        return LowDimEncoder(d, latent_dim, encoder_type=enc_type,
                             hidden=hidden)
    raise ValueError(f"Unknown component output_config: {output_config}")


class StaticFieldEncoder(nn.Module):
    """Small spatial CNN for static component fields [B,C,H,W]."""
    def __init__(self, shape, latent_dim):
        super().__init__()
        C, H, W = [int(x) for x in shape]
        self.n_outputs = int(latent_dim)
        self.activation = nn.Identity()
        self.net = nn.Sequential(
            nn.Conv2d(C, 16, 3, padding=1),
            _group_norm(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            _group_norm(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)))
        self.proj = nn.Linear(32, self.n_outputs)

    def forward(self, x):
        z = self.net(x).flatten(1)
        return self.activation(self.proj(z))


class TimeCurveEncoder(nn.Module):
    """Temporal CNN for time curves [B,T,d] (coordinate channel first)."""
    def __init__(self, shape, in_channels, latent_dim):
        super().__init__()
        self.T = int(shape[0])
        self.in_channels = int(in_channels)
        self.n_outputs = int(latent_dim)
        self.activation = nn.Identity()
        self.temporal = nn.Sequential(
            nn.Conv1d(self.in_channels, 32, kernel_size=5, padding=2),
            _group_norm(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            _group_norm(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Linear(32, self.n_outputs)

    def forward(self, x):
        # x: [B,T,d]
        if x.ndim > 3:
            x = x.flatten(2)
        z = x.transpose(1, 2)  # [B,d,T]
        z = self.temporal(z).flatten(1)
        return self.activation(self.proj(z))


class SpatioTemporalEncoder(nn.Module):
    """Per-frame spatial CNN followed by temporal Conv1d.

    Input [B,T,C,H,W].
    """
    def __init__(self, shape, latent_dim):
        super().__init__()
        T, C, H, W = [int(x) for x in shape]
        self.T, self.C, self.H, self.W = T, C, H, W
        self.n_outputs = int(latent_dim)
        self.activation = nn.Identity()
        self.spatial = nn.Sequential(
            nn.Conv2d(C, 16, 3, padding=1),
            _group_norm(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1),
            _group_norm(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)))
        self.temporal = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            _group_norm(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Linear(32, self.n_outputs)

    def forward(self, x):
        B = x.shape[0]
        xf = x.reshape(B * self.T, self.C, self.H, self.W)
        z = self.spatial(xf).reshape(B, self.T, 32).transpose(1, 2)
        z = self.temporal(z).flatten(1)
        return self.activation(self.proj(z))


class LowDimEncoder(nn.Module):
    """Identity or small MLP for low-dimensional components [B,d]."""
    def __init__(self, in_dim, latent_dim, encoder_type="mlp", hidden=64):
        super().__init__()
        self.in_dim = int(in_dim)
        self.encoder_type = encoder_type
        self.activation = nn.Identity()
        if encoder_type == "identity":
            self.n_outputs = self.in_dim
            self.net = None
        elif encoder_type == "mlp":
            self.n_outputs = int(latent_dim)
            self.net = nn.Sequential(
                nn.Linear(self.in_dim, int(hidden)),
                nn.ReLU(inplace=True),
                nn.Linear(int(hidden), self.n_outputs))
        else:
            raise ValueError(f"Unknown low_dim encoder_type: {encoder_type}")

    def forward(self, x):
        x = x.flatten(1)
        if self.net is None:
            return self.activation(x)
        return self.activation(self.net(x))


class ComponentDecoder(nn.Module):
    """Reconstruction decoder D_k: z -> X_k shape (without batch)."""
    def __init__(self, spec, latent_dim, hparams=None):
        super().__init__()
        hparams = hparams or {}
        self.spec = dict(spec)
        self.output_config = spec["output_config"]
        self.shape = tuple(int(x) for x in spec["shape"])
        self.flat_dim = component_flat_dim(spec)
        latent_dim = int(spec.get("params", {}).get("latent_dim", latent_dim))
        enc_type = spec.get("params", {}).get(
            "encoder_type", hparams.get("tactile_lowdim_encoder", "mlp"))
        self.identity = (self.output_config == "low_dim"
                         and enc_type == "identity")
        if not self.identity:
            self.net = nn.Sequential(
                nn.Linear(int(latent_dim), max(int(latent_dim), 32)),
                nn.ReLU(inplace=True),
                nn.Linear(max(int(latent_dim), 32), self.flat_dim))
        else:
            self.net = None

    def forward(self, z):
        if self.identity:
            return z.flatten(1).reshape((-1,) + self.shape)
        return self.net(z).reshape((-1,) + self.shape)


# ---------------------------------------------------------------------------
# Component checkpoint loading / freezing
# ---------------------------------------------------------------------------
def _resolve_encoder_checkpoint(ckpt_path):
    """Return {component_id: {"encoder_state_dict", "latent_dim", "file"}}."""
    import json as _json
    if ckpt_path is None:
        return None
    paths = [ckpt_path]
    if os.path.isdir(ckpt_path):
        paths = [os.path.join(ckpt_path, "index.json")]
    elif ckpt_path.endswith(".json"):
        paths = [ckpt_path]
    else:
        paths = [ckpt_path]
    p0 = paths[0]
    if p0.endswith(".json"):
        with open(p0, encoding="utf-8") as f:
            idx = _json.load(f)
        base = os.path.dirname(os.path.abspath(p0))
        entries = idx.get("components", idx)
        out = {}
        for cid, entry in entries.items():
            if not isinstance(entry, dict) or "file" not in entry:
                continue
            fp = entry["file"]
            if not os.path.isabs(fp):
                fp = os.path.join(base, fp)
            ck = torch.load(fp, map_location="cpu")
            out[cid] = {
                "encoder_state_dict": ck.get("encoder_state_dict",
                                             ck.get("encoder_state")),
                "latent_dim": entry.get("latent_dim", ck.get("latent_dim")),
                "lowdim_encoder": entry.get("lowdim_encoder",
                                            ck.get("lowdim_encoder")),
                "file": fp,
                "spec": ck.get("spec"),
            }
        return out
    ck = torch.load(p0, map_location="cpu")
    if "components" in ck:
        return {cid: {
            "encoder_state_dict": e.get("encoder_state_dict"),
            "latent_dim": e.get("latent_dim", ck.get("latent_dim")),
            "lowdim_encoder": e.get("lowdim_encoder",
                                    ck.get("lowdim_encoder")),
            "file": p0,
        } for cid, e in ck["components"].items()}
    if "component_id" in ck:
        return {ck["component_id"]: {
            "encoder_state_dict": ck.get("encoder_state_dict"),
            "latent_dim": ck.get("latent_dim"),
            "lowdim_encoder": ck.get("lowdim_encoder"),
            "file": p0,
        }}
    raise ValueError(f"Unrecognized encoder checkpoint: {p0}")


def load_frozen_component_encoder(spec, ckpt_entry, latent_dim,
                                  freeze=True):
    """Construct E_k and load/freeze its weights from a checkpoint entry."""
    latent_dim = int(ckpt_entry.get("latent_dim") or latent_dim)
    spec = dict(spec)
    if spec.get("output_config") == "low_dim" and \
            ckpt_entry.get("lowdim_encoder") is not None:
        spec["params"] = dict(spec.get("params", {}))
        spec["params"]["encoder_type"] = ckpt_entry["lowdim_encoder"]
    enc = build_component_encoder(spec, latent_dim=latent_dim)
    state = ckpt_entry.get("encoder_state_dict")
    if state is None:
        raise ValueError("Checkpoint entry missing encoder_state_dict")
    enc.load_state_dict(state, strict=True)
    if freeze:
        for p in enc.parameters():
            p.requires_grad_(False)
        enc.eval()
    return enc


class ComponentFeaturizer(nn.Module):
    """Unpack packed multi-component input into branches, encode, fuse to z.

    Input can be:
      - flat tensor [B, sum flat_dim] with offsets from manifest specs, or
      - list/tuple/dict of branch tensors matching ``component_specs``.
    Output is a single feature vector z for DomainBed Classifier/algorithms.
    """
    def __init__(self, input_shape, hparams):
        super().__init__()
        self.specs = [dict(s) for s in hparams["tactile_component_specs"]]
        if not self.specs:
            raise ValueError("tactile_component_specs is empty")
        self.latent_dim = int(hparams.get("tactile_component_latent_dim", 32))
        offset = 0
        self.branch_specs = []
        for spec in self.specs:
            shape = tuple(int(x) for x in spec["shape"])
            flat = int(np.prod(shape)) if shape else 1
            entry = dict(spec)
            entry["shape"] = shape
            entry["offset"] = int(spec.get("offset", offset))
            entry["flat_dim"] = flat
            self.branch_specs.append(entry)
            offset = max(offset, entry["offset"] + flat)
        self.total_input_dim = offset
        ckpt_path = hparams.get("tactile_encoder_ckpt")
        if ckpt_path is None:
            ckpt_path = hparams.get("tactile_encoder_ckpt_dir")
        self.encoder_ckpt_path = ckpt_path
        ckpt_map = _resolve_encoder_checkpoint(ckpt_path) if ckpt_path else {}
        freeze = bool(hparams.get("tactile_freeze_encoder", True))
        self.encoders = nn.ModuleDict()
        self._branch_keys = []
        self.branch_output_dims = []
        self.encoder_sources = {}
        for spec in self.branch_specs:
            cid = spec["component_id"]
            entry = ckpt_map.get(cid) if ckpt_map else None
            if entry is not None:
                enc = load_frozen_component_encoder(
                    spec, entry, self.latent_dim, freeze=freeze)
                self.encoder_sources[cid] = {
                    "file": entry.get("file"), "loaded": True,
                    "frozen": freeze}
            else:
                enc_type = spec.get("params", {}).get(
                    "encoder_type", hparams.get("tactile_lowdim_encoder", "mlp"))
                if spec["output_config"] == "low_dim" and enc_type == "identity":
                    enc = build_component_encoder(
                        spec, latent_dim=self.latent_dim, hparams=hparams)
                else:
                    enc = build_component_encoder(
                        spec, latent_dim=self.latent_dim, hparams=hparams)
                self.encoder_sources[cid] = {
                    "file": None, "loaded": False, "frozen": False}
            key = cid.replace(".", "__").replace("/", "_")
            # ModuleDict keys cannot contain '.'; keep a mapping for access
            self._branch_keys.append(key)
            self.encoders[key] = enc
            self.branch_output_dims.append(int(enc.n_outputs))
        self.fusion = hparams.get("tactile_component_fusion", "concat")
        if self.fusion == "concat":
            self.n_outputs = int(sum(self.branch_output_dims))
            self.proj = None
        elif self.fusion in ("mean", "sum"):
            fdim = int(hparams.get("tactile_component_fusion_dim",
                                   max(self.branch_output_dims)))
            self.proj = nn.ModuleList([
                nn.Linear(d, fdim) if d != fdim else nn.Identity()
                for d in self.branch_output_dims])
            self.n_outputs = fdim
        elif self.fusion == "mlp":
            fdim = int(hparams.get("tactile_component_fusion_dim", 64))
            self.proj = nn.Sequential(
                nn.Linear(sum(self.branch_output_dims), fdim),
                nn.ReLU(inplace=True),
                nn.Linear(fdim, fdim))
            self.n_outputs = fdim
        else:
            raise ValueError(f"Unknown tactile_component_fusion: {self.fusion}")
        self.activation = nn.Identity()
        self.frozen = all(
            (not p.requires_grad) for p in self.encoders.parameters())             if ckpt_path else False

    def _unpack(self, x):
        if isinstance(x, dict):
            return [x[s["component_id"]] for s in self.branch_specs]
        if isinstance(x, (list, tuple)):
            return list(x)
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2:
            raise ValueError(f"ComponentFeaturizer expects flat [B,D] or "
                             f"structured list/dict, got {tuple(x.shape)}")
        parts = []
        for s in self.branch_specs:
            o = s["offset"]
            fd = s["flat_dim"]
            if o + fd > x.shape[1]:
                raise ValueError(
                    f"Packed input dim {x.shape[1]} too small for "
                    f"{s['component_id']} offset={o} flat={fd}")
            parts.append(x[:, o:o + fd].reshape((x.shape[0],) + s["shape"]))
        return parts

    def get_encoder(self, component_id):
        key = component_id.replace(".", "__").replace("/", "_")
        return self.encoders[key]

    def encode_branches(self, x):
        parts = self._unpack(x)
        zs = []
        for spec, part in zip(self.branch_specs, parts):
            cid = spec["component_id"]
            zs.append(self.get_encoder(cid)(part))
        return zs

    def forward(self, x):
        zs = self.encode_branches(x)
        if self.fusion == "concat":
            z = torch.cat(zs, dim=1)
        elif self.fusion in ("mean", "sum"):
            zp = [p(z_) for p, z_ in zip(self.proj, zs)]
            z = torch.stack(zp, dim=0)
            z = z.mean(dim=0) if self.fusion == "mean" else z.sum(dim=0)
        else:  # mlp
            z = self.proj(torch.cat(zs, dim=1))
        return self.activation(z)


def Classifier(in_features, out_features, is_nonlinear=False):
    if is_nonlinear:
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, in_features // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 2, in_features // 4),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 4, out_features))
    else:
        return torch.nn.Linear(in_features, out_features)


class WholeFish(nn.Module):
    def __init__(self, input_shape, num_classes, hparams, weights=None):
        super(WholeFish, self).__init__()
        featurizer = Featurizer(input_shape, hparams)
        classifier = Classifier(
            featurizer.n_outputs,
            num_classes,
            hparams['nonlinear_classifier'])
        self.net = nn.Sequential(
            featurizer, classifier
        )
        if weights is not None:
            self.load_state_dict(copy.deepcopy(weights))

    def reset_weights(self, weights):
        self.load_state_dict(copy.deepcopy(weights))

    def forward(self, x):
        return self.net(x)
