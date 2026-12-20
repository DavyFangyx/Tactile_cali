"""Fixed contract for the validated offset marker-removal method."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_MOCAP_TIME_SHIFT_S = 0.40
CAMERA_IDS = (1, 2, 3, 4)
PIPELINE_NAME = "deepfillv2_marker_removal"
INPAINTING_BACKEND = "deepfillv2"
DEFAULT_CHECKPOINT = "models/deepfillv2/deepfillv2_256x256_8x2_places_20200619-10d15793.pth"
DEEPFILLV2_SOURCE = "OpenMMLab/MMagic DeepFillv2 Places365 256x256 checkpoint"

METHOD_1_ID = "method_1_offset"
METHOD_IDS = (METHOD_1_ID,)
DEFAULT_METHOD_ID = METHOD_1_ID

PROJECTION_FIELDS = [
    "session",
    "camera",
    "visual_frame",
    "mocap_frame",
    "marker_id",
    "marker",
    "valid",
    "camera_depth",
    "positive_depth",
    "u",
    "v",
    "image_path",
    "in_image",
    "inside_human_mask",
    "human_mask_distance_px",
    "edge_marker",
    "offset_component_selected",
    "offset_component_min_distance_px",
]

QC_FIELDS = [
    "session",
    "camera",
    "visual_frame",
    "mask_area_px",
    "valid_projected_marker_count",
    "markers_inside_human_mask_count",
    "edge_projected_marker_count",
    "bright_ratio_after",
    "residual_score",
    "qc_flag",
]


@dataclass(frozen=True)
class MarkerRemovalMethod:
    """Immutable, validated repair-mask contract for one official method."""

    method_id: str
    projection_radius_px: int
    local_bright_expand_px: int
    offset_component_search_radius_px: int
    offset_component_expand_px: int
    marker_seed_gray_threshold: int = 85
    marker_seed_hsv_value_threshold: int = 95
    marker_support_gray_threshold: int = 65
    marker_support_hsv_value_threshold: int = 75
    marker_max_chroma: int = 60

    def manifest_parameters(self) -> dict[str, int | str]:
        """Serialize every repair-mask parameter that defines this method."""

        return {
            "id": self.method_id,
            "projection_radius_px": self.projection_radius_px,
            "local_bright_expand_px": self.local_bright_expand_px,
            "offset_component_search_radius_px": self.offset_component_search_radius_px,
            "offset_component_expand_px": self.offset_component_expand_px,
            "marker_seed_gray_threshold": self.marker_seed_gray_threshold,
            "marker_seed_hsv_value_threshold": self.marker_seed_hsv_value_threshold,
            "marker_support_gray_threshold": self.marker_support_gray_threshold,
            "marker_support_hsv_value_threshold": self.marker_support_hsv_value_threshold,
            "marker_max_chroma": self.marker_max_chroma,
        }


METHODS = {
    METHOD_1_ID: MarkerRemovalMethod(
        method_id=METHOD_1_ID,
        projection_radius_px=5,
        local_bright_expand_px=5,
        offset_component_search_radius_px=25,
        offset_component_expand_px=5,
    ),
}


def get_method(method_id: str) -> MarkerRemovalMethod:
    try:
        return METHODS[method_id]
    except KeyError as exc:
        raise ValueError(f"Unsupported marker-removal method: {method_id!r}") from exc


@dataclass(frozen=True)
class RemovalConfig:
    """Run selection and execution settings around an immutable method contract."""

    project_root: Path
    run_dir: Path | None
    method: MarkerRemovalMethod
    command: str
    visual_frame: int | None
    frame_count: int | None
    stride: int
    fps: float
    checkpoint: Path
    device: str
    batch_size: int
    resume: bool
    human_mask_source: str = "run"
    roi_pad_px: int = 128
    roi_min_size_px: int = 256
    roi_max_size_px: int = 512
    roi_merge_distance_px: int = 32
    blend_feather_px: int = 0
    mocap_time_shift_s: float = DEFAULT_MOCAP_TIME_SHIFT_S
    bright_threshold: int = 180
    high_residual_threshold: float = 0.05
    edge_distance_px: int = 8
    calibration_root: Path | None = None
