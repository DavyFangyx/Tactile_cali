"""Persistent CUDA inference for Meta Sapiens-Lite and InsightFace SCRFD-10GF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .inference import InferenceConfig


SAPIENS_SIZE = (1024, 768)  # height, width
SAPIENS_CLASS_COUNT = 28
FACE_PART_IDS = (2, 23, 24, 25, 26, 27)


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float
    landmarks: np.ndarray | None


class FaceModels:
    """The worker-local CUDA index is relative to CUDA_VISIBLE_DEVICES."""

    def __init__(
        self, config: InferenceConfig, device: int, *, profile_prefix: str | None = None,
        detector_log_severity: int = 2,
    ):
        import torch
        import onnxruntime as ort

        if not torch.cuda.is_available() or not 0 <= device < torch.cuda.device_count():
            raise RuntimeError(f"Sapiens CUDA device is unavailable: {device}")
        torch.set_num_threads(1)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high" if config.segmentation_precision == "tf32" else "highest")
        cv2.setNumThreads(1)
        self.torch = torch
        self.device = torch.device("cuda", device)
        self.segmenter = torch.jit.load(config.segmentation_model, map_location=self.device).eval()
        self.segmentation_resize = config.segmentation_resize
        self.segment_dtype = torch.float32
        if config.segmentation_precision == "bf16":
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"CUDA device {device} does not support native bfloat16")
            self.segment_dtype = torch.bfloat16
            self.segmenter.to(dtype=self.segment_dtype)
        self.mean = torch.tensor([123.5, 116.5, 103.5], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([58.5, 57.0, 57.5], device=self.device).view(1, 3, 1, 1)
        self.runtime_version = ort.__version__
        self.torch_version = torch.__version__
        self.detector = _SCRFD(
            ort, config.detector_model, config.detector_input_size, device, profile_prefix, detector_log_severity,
        )

    def detect(self, rgb: np.ndarray, threshold: float) -> list[Detection]:
        return self.detector.detect(rgb, threshold)

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        return self._segment(rgb, self.segmenter)

    def _segment(self, rgb: np.ndarray, segmenter) -> np.ndarray:
        torch = self.torch
        height, width = SAPIENS_SIZE
        if self.segmentation_resize == "letterbox":
            ratio = min(height / rgb.shape[0], width / rgb.shape[1])
            # Multiples of four center-align the content on the half-resolution logits grid.
            inner_height = max(4, round(rgb.shape[0] * ratio / 4) * 4)
            inner_width = max(4, round(rgb.shape[1] * ratio / 4) * 4)
            top, left = (height - inner_height) // 2, (width - inner_width) // 2
            model_rgb = np.zeros((height, width, 3), dtype=np.uint8)
            model_rgb[top:top + inner_height, left:left + inner_width] = cv2.resize(
                rgb, (inner_width, inner_height), interpolation=cv2.INTER_LINEAR,
            )
        else:
            top, left, inner_height, inner_width = 0, 0, height, width
            model_rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        with torch.inference_mode():
            image_tensor = torch.as_tensor(model_rgb, device=self.device).permute(2, 0, 1).unsqueeze(0)
            normalized = ((image_tensor - self.mean) / self.std).to(dtype=self.segment_dtype)
            logits = segmenter(normalized)
            expected = (1, SAPIENS_CLASS_COUNT, height // 2, width // 2)
            if tuple(logits.shape) != expected or logits.device != self.device:
                raise RuntimeError(f"Unexpected Sapiens logits: {logits.shape}, {logits.device}")
            self.segmentation_output_shape = tuple(logits.shape)
            # Interpolate continuous scores before the argmax, as in the official demo.
            content = logits[..., top // 2:(top + inner_height) // 2, left // 2:(left + inner_width) // 2]
            logits = torch.nn.functional.interpolate(
                content, size=rgb.shape[:2], mode="bilinear", align_corners=False,
            )
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Non-finite Sapiens logits")
            return logits.argmax(1)[0].to(torch.uint8).cpu().numpy()

    def details(self) -> dict:
        return {
            "torch": self.torch_version,
            "torch_cuda": self.torch.version.cuda,
            "torch_device": str(self.device),
            "gpu_name": self.torch.cuda.get_device_name(self.device),
            "onnxruntime": self.runtime_version,
            "detector_providers": self.detector.session.get_providers(),
            "detector_provider_options": self.detector.session.get_provider_options(),
            "detector_output_names": self.detector.output_names,
            "segmentation_output_shape": getattr(self, "segmentation_output_shape", None),
        }

    def end_detector_profile(self) -> str:
        return self.detector.session.end_profiling()


class _SCRFD:
    def __init__(self, ort, path: str, side: int, device: int, profile_prefix: str | None, log_severity: int = 2):
        # PyTorch wheels supply the CUDA 12/cuDNN 9 libraries expected by this ORT wheel.
        ort.preload_dlls()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = log_severity
        if profile_prefix is not None:
            options.enable_profiling = True
            options.profile_file_prefix = profile_prefix
        self.session = ort.InferenceSession(
            path, sess_options=options, providers=[("CUDAExecutionProvider", {"device_id": device})],
        )
        self.session.disable_fallback()
        cuda_provider = "CUDAExecutionProvider"
        provider_options = self.session.get_provider_options().get(cuda_provider, {})
        if self.session.get_providers()[0] != cuda_provider or provider_options.get("device_id") != str(device):
            raise RuntimeError(f"SCRFD did not initialize CUDA on device {device}: {self.session.get_providers()}")
        inputs = self.session.get_inputs()
        self.output_names = [output.name for output in self.session.get_outputs()]
        if len(inputs) != 1 or len(self.output_names) != 9 or inputs[0].type != "tensor(float)":
            raise RuntimeError("Expected SCRFD-10GF 3-stride RGB model with five keypoints")
        self.input_shape = inputs[0].shape
        self.input_name = inputs[0].name
        self.side = side
        self._anchor_cache = {side: self._build_anchors(side)}

    def _build_anchors(self, side: int) -> list[tuple[int, np.ndarray]]:
        input_shape = self.input_shape
        if any(isinstance(actual, int) and actual != expected for actual, expected in zip(input_shape, (1, 3, side, side), strict=True)):
            raise RuntimeError(f"Input size {side} does not match SCRFD shape {input_shape}")
        anchors = []
        for stride in (8, 16, 32):
            yy, xx = np.mgrid[:side // stride, :side // stride]
            centers = (np.stack((xx, yy), axis=-1).reshape(-1, 2) * stride).astype(np.float32)
            anchors.append((stride, np.repeat(centers, 2, axis=0)))
        return anchors

    def detect(self, rgb: np.ndarray, threshold: float, *, side: int | None = None) -> list[Detection]:
        side = self.side if side is None else side
        if side not in self._anchor_cache:
            self._anchor_cache[side] = self._build_anchors(side)
        height, width = rgb.shape[:2]
        scale = side / max(height, width)
        resized_width = max(1, int(width * scale))
        resized_height = max(1, int(height * scale))
        image = np.zeros((side, side, 3), dtype=np.uint8)
        image[:resized_height, :resized_width] = cv2.resize(rgb, (resized_width, resized_height))
        blob = cv2.dnn.blobFromImage(image, 1.0 / 128.0, mean=(127.5, 127.5, 127.5))
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        boxes, scores, landmarks = [], [], []
        factor = np.array([width / resized_width, height / resized_height], dtype=np.float32)
        for index, (stride, anchors) in enumerate(self._anchor_cache[side]):
            level_scores = outputs[index].reshape(-1)
            level_boxes = outputs[index + 3].reshape(-1, 4)
            level_points = outputs[index + 6].reshape(-1, 5, 2)
            if not len(anchors) == len(level_scores) == len(level_boxes) == len(level_points):
                raise RuntimeError("SCRFD output and anchor shapes disagree")
            if any(not np.isfinite(array).all() for array in (level_scores, level_boxes, level_points)):
                raise RuntimeError("Non-finite SCRFD outputs")
            indices = np.flatnonzero(level_scores >= threshold)
            offsets = level_boxes[indices] * stride
            centers = anchors[indices]
            corners = np.concatenate((centers - offsets[:, :2], centers + offsets[:, 2:]), axis=1)
            boxes.extend(corners * np.tile(factor, 2))
            scores.extend(float(score) for score in level_scores[indices])
            landmarks.extend((centers[:, None, :] + level_points[indices] * stride) * factor)
        if not boxes:
            return []
        xywh = np.asarray(boxes).copy()
        xywh[:, 2:] -= xywh[:, :2]
        selected = cv2.dnn.NMSBoxes(xywh.tolist(), scores, threshold - 1e-6, 0.4)
        return [Detection(tuple(float(x) for x in boxes[i]), scores[i], landmarks[i]) for i in selected]
