"""DeepFillv2 generator matching the OpenMMLab Places checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contextual_attention import ContextualAttentionNeck
from .layers import GLDilationNeck, SimpleGatedConvModule


class DeepFillEncoder(nn.Module):
    def __init__(self, encoder_type: str = "stage1", channel_factor: float = 0.75, **kwargs) -> None:
        super().__init__()
        channel_list_dict = {
            "stage1": [32, 64, 64, 128, 128, 128],
            "stage2_conv": [32, 32, 64, 64, 128, 128],
            "stage2_attention": [32, 32, 64, 128, 128, 128],
        }
        channel_list = [int(x * channel_factor) for x in channel_list_dict[encoder_type]]
        kernel_size_list = [5, 3, 3, 3, 3, 3]
        stride_list = [1, 2, 1, 2, 1, 1]
        in_channels = 5
        for i, out_channels in enumerate(channel_list):
            kernel_size = kernel_size_list[i]
            self.add_module(
                f"enc{i + 1}",
                SimpleGatedConvModule(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride_list[i],
                    padding=(kernel_size - 1) // 2,
                    act_cfg=dict(type="ELU"),
                    **kwargs,
                ),
            )
            in_channels = out_channels

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        for i in range(6):
            x = getattr(self, f"enc{i + 1}")(x)
        return {"out": x}


class DeepFillDecoder(nn.Module):
    def __init__(self, in_channels: int, channel_factor: float = 1.0, **kwargs) -> None:
        super().__init__()
        channel_list = [128, 128, 64, 64, 32, 16, 3]
        channel_list = [int(x * channel_factor) for x in channel_list]
        channel_list[-1] = 3
        for i, out_channels in enumerate(channel_list):
            conv_kwargs = dict(kwargs)
            if i == 6:
                conv_kwargs["feat_act_cfg"] = None
                act_cfg = None
            else:
                act_cfg = dict(type="ELU")
            self.add_module(
                f"dec{i + 1}",
                SimpleGatedConvModule(in_channels, out_channels, kernel_size=3, padding=1, act_cfg=act_cfg, **conv_kwargs),
            )
            in_channels = out_channels
        self.out_act = nn.Tanh()

    def forward(self, input_dict: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        x = input_dict["out"] if isinstance(input_dict, dict) else input_dict
        for i in range(7):
            x = getattr(self, f"dec{i + 1}")(x)
            if i in (1, 3):
                x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.out_act(x)


class GLEncoderDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        conv_kwargs = dict(padding_mode="reflect")
        self.encoder = DeepFillEncoder(encoder_type="stage1", channel_factor=0.75, **conv_kwargs)
        self.decoder = DeepFillDecoder(in_channels=96, channel_factor=0.75, **conv_kwargs)
        self.dilation_neck = GLDilationNeck(in_channels=96, act_cfg=dict(type="ELU"), **conv_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)["out"]
        x = self.dilation_neck(x)
        return self.decoder({"out": x})


class DeepFillRefiner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        conv_kwargs = dict(padding_mode="reflect")
        self.encoder_attention = DeepFillEncoder(encoder_type="stage2_attention", channel_factor=0.75, **conv_kwargs)
        self.encoder_conv = DeepFillEncoder(encoder_type="stage2_conv", channel_factor=0.75, **conv_kwargs)
        self.contextual_attention_neck = ContextualAttentionNeck(in_channels=96, padding_mode="reflect")
        self.dilation_neck = GLDilationNeck(in_channels=96, act_cfg=dict(type="ELU"), **conv_kwargs)
        self.decoder = DeepFillDecoder(in_channels=192, channel_factor=1.0, **conv_kwargs)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        conv_x = self.dilation_neck(self.encoder_conv(x)["out"])
        attention_x = self.encoder_attention(x)["out"]
        resized_mask = F.interpolate(mask, size=attention_x.shape[-2:], mode="nearest")
        attention_x, offset = self.contextual_attention_neck(attention_x, resized_mask)
        x = torch.cat([conv_x, attention_x], dim=1)
        return self.decoder({"out": x}), offset


class DeepFillEncoderDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stage1 = GLEncoderDecoder()
        self.stage2 = DeepFillRefiner()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        input_x = x.clone()
        masked_img = input_x[:, :3]
        mask = input_x[:, -1:]
        stage1_res = self.stage1(x)
        stage1_img = stage1_res * mask + masked_img * (1.0 - mask)
        stage2_input = torch.cat([stage1_img, input_x[:, 3:]], dim=1)
        stage2_res, _offset = self.stage2(stage2_input, mask)
        return stage1_res, stage2_res


def load_deepfillv2_generator(checkpoint: Path, device: str) -> DeepFillEncoderDecoder:
    if not checkpoint.exists():
        raise FileNotFoundError(f"DeepFillv2 checkpoint does not exist: {checkpoint}")
    model = DeepFillEncoderDecoder()
    payload = torch.load(checkpoint, map_location="cpu")
    state = payload.get("state_dict", payload)
    generator_state = {}
    for key, value in state.items():
        if key.startswith("generator."):
            generator_state[key[len("generator.") :]] = value
    if not generator_state:
        raise RuntimeError(f"Checkpoint has no generator.* weights: {checkpoint}")
    incompatible = model.load_state_dict(generator_state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "DeepFillv2 checkpoint is incompatible: "
            f"missing={incompatible.missing_keys[:8]} unexpected={incompatible.unexpected_keys[:8]}"
        )
    model.to(device)
    model.eval()
    return model
