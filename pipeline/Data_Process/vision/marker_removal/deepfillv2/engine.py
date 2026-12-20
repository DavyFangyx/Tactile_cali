"""DeepFillv2 ROI inference engine."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import load_deepfillv2_generator
from .roi import blend_roi, crop_to_square, repair_rois, uncrop_from_square


class DeepFillV2Inpainter:
    def __init__(
        self,
        checkpoint: Path,
        device: str,
        *,
        batch_size: int,
        roi_pad_px: int,
        roi_min_size_px: int,
        roi_max_size_px: int,
        roi_merge_distance_px: int,
        blend_feather_px: int,
    ) -> None:
        self.device = resolve_device(device)
        self.batch_size = int(batch_size)
        self.roi_pad_px = int(roi_pad_px)
        self.roi_min_size_px = int(roi_min_size_px)
        self.roi_max_size_px = int(roi_max_size_px)
        self.roi_merge_distance_px = int(roi_merge_distance_px)
        self.blend_feather_px = int(blend_feather_px)
        self.model = load_deepfillv2_generator(Path(checkpoint), self.device)

    def repair(self, image_bgr: np.ndarray, repair_mask: np.ndarray, human_mask: np.ndarray | None = None) -> np.ndarray:
        rois = repair_rois(
            repair_mask,
            pad=self.roi_pad_px,
            min_size=self.roi_min_size_px,
            max_size=self.roi_max_size_px,
            merge_distance=self.roi_merge_distance_px,
        )
        if not rois:
            return image_bgr.copy()
        output = image_bgr.copy()
        prepared = []
        for index, roi in enumerate(rois):
            square_image, square_mask, pads, shape_info = crop_to_square(output, repair_mask, roi)
            prepared.append((index, roi, square_image, square_mask, pads, shape_info))

        by_size: dict[int, list[tuple]] = defaultdict(list)
        for item in prepared:
            by_size[item[2].shape[0]].append(item)

        repaired_by_index: dict[int, np.ndarray] = {}
        for _target_size, items in by_size.items():
            for start in range(0, len(items), self.batch_size):
                batch_items = items[start : start + self.batch_size]
                image_tensor = torch.cat([image_to_tensor(item[2]) for item in batch_items], dim=0).to(self.device)
                mask_tensor = torch.cat([mask_to_tensor(item[3]) for item in batch_items], dim=0).to(self.device)
                masked = image_tensor * (1.0 - mask_tensor)
                ones = torch.ones_like(mask_tensor)
                model_input = torch.cat([masked, ones, mask_tensor], dim=1)
                with torch.inference_mode():
                    _stage1, stage2 = self.model(model_input)
                repaired = tensor_to_images(stage2)
                for item, repaired_square in zip(batch_items, repaired, strict=True):
                    repaired_by_index[item[0]] = uncrop_from_square(repaired_square, item[4], item[5])

        for index, roi, _square_image, _square_mask, _pads, _shape_info in prepared:
            roi_image = output[roi.y1 : roi.y2, roi.x1 : roi.x2].copy()
            roi_mask = repair_mask[roi.y1 : roi.y2, roi.x1 : roi.x2]
            roi_human_mask = None
            if human_mask is not None:
                roi_human_mask = human_mask[roi.y1 : roi.y2, roi.x1 : roi.x2]
            blended = blend_roi(roi_image, repaired_by_index[index], roi_mask, self.blend_feather_px, roi_human_mask)
            output[roi.y1 : roi.y2, roi.x1 : roi.x2] = blended
        return output


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        return "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but unavailable: {device}")
        if ":" in device:
            index = int(device.split(":", 1)[1])
            if index >= torch.cuda.device_count():
                raise RuntimeError(f"CUDA device index {index} is unavailable; device_count={torch.cuda.device_count()}")
            torch.cuda.set_device(index)
        return device
    raise ValueError(f"Unsupported device {device!r}; expected cpu, auto, cuda, or cuda:<index>")


def image_to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    image_rgb = image_rgb / 127.5 - 1.0
    return torch.from_numpy(image_rgb.transpose(2, 0, 1)).unsqueeze(0)


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    binary = (mask > 0).astype(np.float32)
    return torch.from_numpy(binary).unsqueeze(0).unsqueeze(0)


def tensor_to_images(tensor: torch.Tensor) -> list[np.ndarray]:
    tensor = tensor.detach().float().cpu().clamp(-1, 1)
    array = ((tensor.numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    images = []
    for item in array:
        rgb = item.transpose(1, 2, 0)
        images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return images
