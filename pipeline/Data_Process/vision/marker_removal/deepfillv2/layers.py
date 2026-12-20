"""Minimal DeepFillv2 layers matching OpenMMLab checkpoint keys."""

from __future__ import annotations

import copy
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, build_activation_layer


class SimpleGatedConvModule(nn.Module):
    """Gated convolution module with OpenMMLab-compatible parameter names."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        feat_act_cfg: Optional[dict] = dict(type="ELU"),
        gate_act_cfg: Optional[dict] = dict(type="Sigmoid"),
        **kwargs,
    ) -> None:
        super().__init__()
        kwargs_ = copy.deepcopy(kwargs)
        kwargs_["act_cfg"] = None
        self.with_feat_act = feat_act_cfg is not None
        self.with_gate_act = gate_act_cfg is not None
        self.conv = ConvModule(in_channels, out_channels * 2, kernel_size, **kwargs_)
        if self.with_feat_act:
            self.feat_act = build_activation_layer(feat_act_cfg)
        if self.with_gate_act:
            self.gate_act = build_activation_layer(gate_act_cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x, gate = torch.split(x, x.size(1) // 2, dim=1)
        if self.with_feat_act:
            x = self.feat_act(x)
        if self.with_gate_act:
            gate = self.gate_act(gate)
        return x * gate


class GLDilationNeck(nn.Module):
    def __init__(self, in_channels: int = 96, act_cfg: dict | None = dict(type="ELU"), **kwargs) -> None:
        super().__init__()
        self.dilation_convs = nn.Sequential(
            *[
                SimpleGatedConvModule(
                    in_channels,
                    in_channels,
                    kernel_size=3,
                    padding=2 ** (i + 1),
                    dilation=2 ** (i + 1),
                    stride=1,
                    act_cfg=act_cfg,
                    **kwargs,
                )
                for i in range(4)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dilation_convs(x)
