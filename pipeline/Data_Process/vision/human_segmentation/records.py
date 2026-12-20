"""Shared records for RGB human segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FrameRecord:
    session: str
    date: str
    camera_id: int
    visual_frame: int
    visual_time_s: float
    image_path: Path
    mask_path: Path


@dataclass
class DetectionState:
    previous_mask: np.ndarray | None = None
    previous_centroid: tuple[float, float] | None = None


@dataclass(frozen=True)
class MaskCandidate:
    mask: np.ndarray
    conf: float
    bbox: tuple[float, float, float, float]
