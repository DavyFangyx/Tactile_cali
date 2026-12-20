"""Constants for RGB human segmentation."""

from Data_Process.common.sources import DEFAULT_PROJECT_ROOT

CAMERA_IDS = (1, 2, 3, 4)
DEFAULT_PROMPT = "person"
OUTPUT_PIPELINE_NAME = "sam31"

INDEX_FIELDS = [
    "session",
    "date",
    "camera",
    "visual_frame",
    "visual_time_s",
    "image_path",
    "mask_path",
    "conf",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "mask_area",
    "status",
    "bbox_source",
]
FAILURE_FIELDS = ["session", "date", "camera", "visual_frame", "visual_time_s", "image_path", "reason"]
