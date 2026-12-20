"""Contextual attention modules used by DeepFillv2."""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import SimpleGatedConvModule


class ContextualAttentionModule(nn.Module):
    def __init__(
        self,
        unfold_raw_kernel_size: int = 4,
        unfold_raw_stride: int = 2,
        unfold_raw_padding: int = 1,
        unfold_corr_kernel_size: int = 3,
        unfold_corr_stride: int = 1,
        unfold_corr_dilation: int = 1,
        unfold_corr_padding: int = 1,
        scale: float = 0.5,
        fuse_kernel_size: int = 3,
        softmax_scale: float = 10,
        return_attention_score: bool = True,
    ) -> None:
        super().__init__()
        self.unfold_raw_kernel_size = unfold_raw_kernel_size
        self.unfold_raw_stride = unfold_raw_stride
        self.unfold_raw_padding = unfold_raw_padding
        self.unfold_corr_kernel_size = unfold_corr_kernel_size
        self.unfold_corr_stride = unfold_corr_stride
        self.unfold_corr_dilation = unfold_corr_dilation
        self.unfold_corr_padding = unfold_corr_padding
        self.scale = scale
        self.with_fuse_correlation = fuse_kernel_size > 1
        self.softmax_scale = softmax_scale
        self.return_attention_score = return_attention_score
        if self.with_fuse_correlation:
            fuse_kernel = torch.eye(fuse_kernel_size).view(1, 1, fuse_kernel_size, fuse_kernel_size)
            self.register_buffer("fuse_kernel", fuse_kernel)
            self.fuse_conv = partial(F.conv2d, padding=(fuse_kernel_size - 1) // 2, stride=1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor | None = None):
        raw_context = context
        raw_context_cols = self.im2col(raw_context, self.unfold_raw_kernel_size, self.unfold_raw_stride, self.unfold_raw_padding, return_cols=True)
        x = F.interpolate(x, scale_factor=self.scale, mode="nearest")
        context = F.interpolate(context, scale_factor=self.scale, mode="nearest")
        context_cols = self.im2col(
            context,
            self.unfold_corr_kernel_size,
            self.unfold_corr_stride,
            self.unfold_corr_padding,
            self.unfold_corr_dilation,
            normalize=True,
            return_cols=True,
        )
        h_unfold, w_unfold = self.calculate_unfold_hw(
            context.size()[-2:],
            kernel_size=self.unfold_corr_kernel_size,
            stride=self.unfold_corr_stride,
            padding=self.unfold_corr_padding,
            dilation=self.unfold_corr_dilation,
        )
        context_cols = context_cols.reshape(-1, *context_cols.shape[2:])
        correlation_map = self.patch_correlation(x, context_cols)
        if self.with_fuse_correlation:
            correlation_map = self.fuse_correlation_map(correlation_map, h_unfold, w_unfold)
        correlation_map = self.mask_correlation_map(correlation_map, mask=mask)
        attention_score = self.softmax(correlation_map * self.softmax_scale)
        raw_context_filter = raw_context_cols.reshape(-1, *raw_context_cols.shape[2:])
        output = self.patch_copy_deconv(attention_score, raw_context_filter)
        output = output / self.calculate_overlap_factor(attention_score)
        if self.return_attention_score:
            n, _, h_s, w_s = attention_score.size()
            attention_score = attention_score.view(n, h_unfold, w_unfold, h_s, w_s)
            return output, attention_score
        return output

    def patch_correlation(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        n, _, h_in, w_in = x.size()
        patch_corr = F.conv2d(
            x.view(1, -1, h_in, w_in),
            kernel,
            stride=self.unfold_corr_stride,
            padding=self.unfold_corr_padding,
            dilation=self.unfold_corr_dilation,
            groups=n,
        )
        h_out, w_out = patch_corr.size()[-2:]
        return patch_corr.view(n, -1, h_out, w_out)

    def patch_copy_deconv(self, attention_score: torch.Tensor, context_filter: torch.Tensor) -> torch.Tensor:
        n, _, h, w = attention_score.size()
        attention_score = attention_score.view(1, -1, h, w)
        output = F.conv_transpose2d(attention_score, context_filter, stride=self.unfold_raw_stride, padding=self.unfold_raw_padding, groups=n)
        h_out, w_out = output.size()[-2:]
        return output.view(n, -1, h_out, w_out)

    def fuse_correlation_map(self, correlation_map: torch.Tensor, h_unfold: int, w_unfold: int) -> torch.Tensor:
        n, _, h_map, w_map = correlation_map.size()
        map_ = correlation_map.permute(0, 2, 3, 1).reshape(n, h_map * w_map, h_unfold * w_unfold, 1)
        map_ = self.fuse_conv(map_.permute(0, 3, 1, 2).contiguous(), self.fuse_kernel)
        correlation_map = map_.view(n, h_unfold, w_unfold, h_map, w_map)
        map_ = correlation_map.permute(0, 2, 1, 4, 3).reshape(n, 1, h_unfold * w_unfold, h_map * w_map)
        map_ = self.fuse_conv(map_, self.fuse_kernel)
        correlation_map = map_.view(n, w_unfold, h_unfold, w_map, h_map).permute(0, 4, 3, 2, 1)
        return correlation_map.reshape(n, -1, h_unfold, w_unfold)

    @staticmethod
    def calculate_unfold_hw(input_size, kernel_size=3, stride=1, dilation=1, padding=0):
        h_in, w_in = input_size
        h_unfold = int((h_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)
        w_unfold = int((w_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)
        return h_unfold, w_unfold

    def calculate_overlap_factor(self, attention_score: torch.Tensor) -> torch.Tensor:
        h, w = attention_score.shape[-2:]
        ones_input = torch.ones(1, 1, h, w).to(attention_score)
        ones_filter = torch.ones(1, 1, self.unfold_raw_kernel_size, self.unfold_raw_kernel_size).to(attention_score)
        overlap = F.conv_transpose2d(ones_input, ones_filter, stride=self.unfold_raw_stride, padding=self.unfold_raw_padding)
        overlap[overlap == 0] = 1.0
        return overlap

    def mask_correlation_map(self, correlation_map: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is not None:
            mask = F.interpolate(mask, scale_factor=self.scale, mode="nearest")
            mask_cols = self.im2col(
                mask,
                self.unfold_corr_kernel_size,
                self.unfold_corr_stride,
                self.unfold_corr_padding,
                self.unfold_corr_dilation,
            )
            mask_cols = (mask_cols.sum(dim=1, keepdim=True) > 0).float()
            mask_cols = mask_cols.permute(0, 2, 1).reshape(mask.size(0), -1, 1, 1)
            mask_cols[mask_cols == 1] = -float("inf")
            correlation_map = correlation_map + mask_cols
        return correlation_map

    @staticmethod
    def im2col(img: torch.Tensor, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, normalize: bool = False, return_cols: bool = False) -> torch.Tensor:
        img_unfold = F.unfold(img, kernel_size, stride=stride, padding=padding, dilation=dilation)
        if normalize:
            norm = torch.sqrt((img_unfold**2).sum(dim=1, keepdim=True))
            eps = torch.tensor([1e-4]).to(img)
            img_unfold = img_unfold / torch.max(norm, eps)
        if return_cols:
            img_unfold_ = img_unfold.permute(0, 2, 1)
            n, num_cols = img_unfold_.size()[:2]
            return img_unfold_.view(n, num_cols, img.size(1), kernel_size, kernel_size)
        return img_unfold


class ContextualAttentionNeck(nn.Module):
    def __init__(self, in_channels: int = 96, act_cfg: dict | None = dict(type="ELU"), **kwargs) -> None:
        super().__init__()
        self.contextual_attention = ContextualAttentionModule(softmax_scale=10.0)
        self.conv1 = SimpleGatedConvModule(in_channels, in_channels, 3, padding=1, act_cfg=act_cfg, **kwargs)
        self.conv2 = SimpleGatedConvModule(in_channels, in_channels, 3, padding=1, act_cfg=act_cfg, **kwargs)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        x, offset = self.contextual_attention(x, x, mask)
        x = self.conv1(x)
        x = self.conv2(x)
        return x, offset
