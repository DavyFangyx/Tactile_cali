"""SAM3.1 model loading and output conversion."""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from .records import MaskCandidate


class Sam31VideoTracker:
    def __init__(
        self,
        model_dir: Path,
        checkpoint: Path | None,
        device: str,
        prompt: str,
        confidence_threshold: float,
    ) -> None:
        self.model_dir = model_dir
        self.checkpoint = prepare_video_checkpoint(checkpoint or find_sam31_checkpoint(model_dir))
        self.device = device
        self.prompt = prompt
        self.confidence_threshold = confidence_threshold

        try:
            os.environ.setdefault("LOG_LEVEL", "WARNING")
            os.environ.setdefault("TQDM_DISABLE", "1")
            warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API.*")
            warnings.filterwarnings("ignore", message="Importing from timm.models.layers is deprecated.*")
            import torch
            from sam3.model_builder import build_sam3_predictor
        except ImportError as exc:
            raise RuntimeError(
                "Missing SAM3.1 dependencies. Activate the remote conda environment "
                "Tactile and install facebookresearch/sam3."
            ) from exc

        prepare_torch_device(torch, device)
        with open(os.devnull, "w", encoding="utf-8") as devnull, contextlib.redirect_stdout(devnull):
            self.predictor = build_sam3_predictor(
                checkpoint_path=str(self.checkpoint),
                version="sam3.1",
                compile=False,
                warm_up=False,
                max_num_objects=16,
                multiplex_count=16,
                use_fa3=False,
                use_rope_real=False,
                async_loading_frames=True,
                default_output_prob_thresh=confidence_threshold,
            )

    def track(self, image_paths: list[Path], *, init_search_frames: int = 0) -> dict[int, list[MaskCandidate]]:
        if not image_paths:
            return {}
        sequence_paths = image_paths if len(image_paths) > 1 else [image_paths[0], image_paths[0]]
        with tempfile.TemporaryDirectory(prefix="sam31_video_sequence_") as tmpdir:
            sequence_dir = Path(tmpdir)
            for index, image_path in enumerate(sequence_paths):
                suffix = image_path.suffix.lower() or ".jpg"
                link_path = sequence_dir / f"{index:06d}{suffix}"
                try:
                    os.symlink(image_path, link_path)
                except OSError:
                    link_path.write_bytes(image_path.read_bytes())

            max_init_frame = min(max(init_search_frames, 0), len(image_paths) - 1)
            for init_frame_index in range(max_init_frame + 1):
                session_id = self._start_session(sequence_dir)
                try:
                    return self._track_from_session(session_id, len(image_paths), init_frame_index)
                except RuntimeError as exc:
                    if not is_missing_prompt_points_error(exc):
                        raise
                    if init_frame_index == max_init_frame:
                        return {}
                finally:
                    self.predictor.handle_request({"type": "close_session", "session_id": session_id})
            return {}

    def _track_from_session(
        self,
        session_id: str,
        original_frame_count: int,
        init_frame_index: int,
    ) -> dict[int, list[MaskCandidate]]:
        outputs_by_frame: dict[int, list[MaskCandidate]] = {}
        with suppress_sam3_progress_output():
            prompt_response = self.predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": init_frame_index,
                    "text": self.prompt,
                    "output_prob_thresh": self.confidence_threshold,
                }
            )
        if isinstance(prompt_response, dict) and prompt_response.get("outputs") is not None:
            outputs_by_frame[init_frame_index] = candidates_from_video_output(prompt_response["outputs"])

        for direction in ("forward", "backward"):
            with suppress_sam3_progress_output():
                for response in self.predictor.handle_stream_request(
                    {
                        "type": "propagate_in_video",
                        "session_id": session_id,
                        "propagation_direction": direction,
                        "start_frame_index": init_frame_index,
                        "output_prob_thresh": self.confidence_threshold,
                    }
                ):
                    frame_index = int(response["frame_index"])
                    outputs_by_frame[frame_index] = candidates_from_video_output(response["outputs"])

        if original_frame_count == 1 and 0 not in outputs_by_frame and 1 in outputs_by_frame:
            outputs_by_frame[0] = outputs_by_frame[1]
        return {
            frame_index: candidates
            for frame_index, candidates in outputs_by_frame.items()
            if frame_index < original_frame_count
        }

    def _start_session(self, sequence_dir: Path) -> str:
        inference_state = self.predictor.model.init_state(
            resource_path=str(sequence_dir),
            offload_video_to_cpu=True,
            async_loading_frames=True,
        )
        session_id = str(uuid.uuid4())
        now = time.time()
        self.predictor._all_inference_states[session_id] = {
            "state": inference_state,
            "session_id": session_id,
            "start_time": now,
            "last_use_time": now,
        }
        return session_id


@contextlib.contextmanager
def suppress_sam3_progress_output():
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


def is_missing_prompt_points_error(exc: RuntimeError) -> bool:
    return "No points are provided" in str(exc)


def prepare_torch_device(torch_module, device: str) -> str:
    if device == "cpu":
        return "cpu"
    if not device.startswith("cuda"):
        raise ValueError(f"Unsupported device {device!r}; expected 'cpu', 'cuda', or 'cuda:<index>'")
    if not torch_module.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")
    if ":" in device:
        raw_index = device.split(":", 1)[1]
        if not raw_index.isdigit():
            raise ValueError(f"Invalid CUDA device index in {device!r}")
        index = int(raw_index)
        if index >= torch_module.cuda.device_count():
            raise RuntimeError(f"CUDA device index {index} is unavailable; device_count={torch_module.cuda.device_count()}")
        torch_module.cuda.set_device(index)
    return "cuda"


def find_sam31_checkpoint(model_dir: Path) -> Path:
    if not model_dir.exists():
        raise FileNotFoundError(f"SAM3.1 model directory does not exist: {model_dir}")
    candidates = [
        model_dir / "checkpoints" / "sam3.1_multiplex.pt",
        model_dir / "sam3.1_multiplex.pt",
        model_dir / "checkpoints" / "sam3.1_multiplex_fp16.pt",
        model_dir / "sam3.1_multiplex_fp16.pt",
        model_dir / "checkpoints" / "sam3.1_multiplex_fp16.safetensors",
        model_dir / "sam3.1_multiplex_fp16.safetensors",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find a SAM3.1 checkpoint under {model_dir}")


def prepare_video_checkpoint(checkpoint: Path) -> Path:
    if checkpoint.suffix != ".safetensors":
        return checkpoint
    cached = checkpoint.with_suffix(".pt")
    if cached.exists() and cached.stat().st_mtime >= checkpoint.stat().st_mtime:
        return cached
    try:
        import torch
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("Missing torch or safetensors in the active Python environment.") from exc
    state = load_file(str(checkpoint), device="cpu")
    torch.save(state, cached)
    return cached


def candidates_from_video_output(output: dict[str, Any]) -> list[MaskCandidate]:
    missing = [field for field in ("out_binary_masks", "out_boxes_xywh", "out_probs") if output.get(field) is None]
    if missing:
        raise RuntimeError(f"SAM3.1 video output is missing required field(s): {missing}")
    masks_np = np.asarray(output["out_binary_masks"])
    boxes_np = np.asarray(output["out_boxes_xywh"], dtype=np.float32)
    probs_np = np.asarray(output["out_probs"], dtype=np.float32).reshape(-1)

    if masks_np.ndim == 2:
        masks_np = masks_np[None, ...]
    if masks_np.ndim != 3:
        raise RuntimeError(f"SAM3.1 video masks must have shape NxHxW, got {masks_np.shape}")
    if boxes_np.ndim != 2 or boxes_np.shape[1] < 4:
        raise RuntimeError(f"SAM3.1 video boxes must have shape Nx4+, got {boxes_np.shape}")
    if not (len(masks_np) == len(boxes_np) == len(probs_np)):
        raise RuntimeError(
            "SAM3.1 video output length mismatch: "
            f"masks={len(masks_np)} boxes={len(boxes_np)} probs={len(probs_np)}"
        )

    candidates: list[MaskCandidate] = []
    for index, raw_mask in enumerate(masks_np):
        x, y, width, height = (float(value) for value in boxes_np[index, :4])
        bbox = (x, y, x + width, y + height)
        candidates.append(MaskCandidate(mask=raw_mask.astype(np.float32), conf=float(probs_np[index]), bbox=bbox))
    return candidates


