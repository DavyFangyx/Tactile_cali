"""Strict media decoding, mask-limited compositing, and JPEG validation."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import cv2
import numpy as np
import turbojpeg
from PIL import Image, ImageFile, JpegImagePlugin


@dataclass(frozen=True)
class JpegEncoding:
    quantization: dict[int, list[int]]
    subsampling: int
    progressive: bool
    icc_profile: bytes | None


def decode_jpeg(data: bytes) -> tuple[np.ndarray, JpegEncoding]:
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("Missing JPEG start or end marker")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as image:
            if image.mode != "RGB":
                raise ValueError(f"Expected three-channel RGB JPEG, got {image.mode}")
            if image.getexif().get(274, 1) != 1:
                raise ValueError("RGB annotation coordinates require an unrotated JPEG")
            encoding = JpegEncoding(
                image.quantization,
                JpegImagePlugin.get_sampling(image),
                bool(image.info.get("progressive", False)),
                image.info.get("icc_profile"),
            )
            dimensions = image.size
        pixels = np.asarray(turbojpeg.decompress(data, pixelformat=turbojpeg.PF.RGB, raise_on_warnings=True))
        if pixels.shape != (*dimensions[::-1], 3):
            raise ValueError("JPEG header and decoded pixel dimensions disagree")
        return pixels, encoding
    except (OSError, RuntimeError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"Invalid JPEG: {error}") from error


def decode_person_mask(data: bytes, shape: tuple[int, int]) -> np.ndarray:
    if not data.endswith(b"\x00\x00\x00\x00IEND\xae\x42\x60\x82"):
        raise ValueError("Missing or invalid PNG end chunk")
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError("Pillow truncation tolerance must be disabled")
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
            if image.mode not in ("L", "1") or image.size != shape[::-1] or "transparency" in image.info:
                raise ValueError(f"Expected single-channel PNG aligned to image, got {image.mode} {image.size}")
            image.verify()
        with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
            mask = np.asarray(image, dtype=np.uint8)
            if image.mode == "1":
                mask = mask * 255
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"Invalid human mask PNG: {error}") from error
    if mask.size == 0:
        raise ValueError("Empty human mask PNG")
    if cv2.countNonZero(cv2.inRange(mask, 1, 254)):
        raise ValueError("Human mask PNG must contain only 0 and 255")
    return mask


def pixel_box(coords, width: int, height: int) -> tuple[int, int, int, int]:
    """Return an enclosing half-open pixel box, clamped to the image."""
    x1, y1, x2, y2 = coords
    return (
        min(width, max(0, math.floor(x1))),
        min(height, max(0, math.floor(y1))),
        min(width, max(0, math.ceil(x2))),
        min(height, max(0, math.ceil(y2))),
    )


def compose_blur(
    image: np.ndarray,
    mask: np.ndarray,
    origin: tuple[int, int],
    sigma_fraction: float,
    feather_fraction: float,
) -> tuple[np.ndarray, dict]:
    """Composite a local Gaussian blur with inward-only feathering."""
    left, top = origin
    height, width = mask.shape
    short_side = min(height, width)
    sigma = max(2.0, sigma_fraction * short_side)
    halo = math.ceil(3 * sigma)
    y1, x1 = max(0, top - halo), max(0, left - halo)
    y2 = min(image.shape[0], top + height + halo)
    x2 = min(image.shape[1], left + width + halo)
    source = image[y1:y2, x1:x2]
    # Pre-shrink large crops for a strong blur without an expensive full-size convolution.
    scale = max(1, round(sigma / 3.0))
    if scale > 1:
        resized = (max(1, round(source.shape[1] / scale)), max(1, round(source.shape[0] / scale)))
        smoothed = cv2.resize(source, resized, interpolation=cv2.INTER_AREA)
        smoothed = cv2.GaussianBlur(smoothed, (0, 0), sigma / scale)
        smoothed = cv2.resize(smoothed, source.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    else:
        smoothed = cv2.GaussianBlur(source, (0, 0), sigma)
    crop_y, crop_x = top - y1, left - x1
    blur = smoothed[crop_y:crop_y + height, crop_x:crop_x + width]
    original = image[top:top + height, left:left + width]

    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_5)[1:-1, 1:-1]
    feather = max(1.0, feather_fraction * short_side)
    alpha = np.minimum(distance / feather, 1.0)
    alpha[~mask] = 0
    blended = np.rint(original + (blur.astype(np.float32) - original) * alpha[..., None]).astype(np.uint8)
    blended[~mask] = original[~mask]
    output = image.copy()
    output[top:top + height, left:left + width] = blended

    diff = cv2.absdiff(output, image)
    difference_present = cv2.bitwise_not(cv2.inRange(diff, (0, 0, 0), (0, 0, 0)))
    changed_total = cv2.countNonZero(difference_present)
    changed_inside = cv2.countNonZero(difference_present[top:top + height, left:left + width][mask].reshape(-1, 1))
    changed_outside = changed_total - changed_inside
    if changed_outside:
        raise RuntimeError(f"Compositing changed {changed_outside} pixels outside the mask")
    return output, {
        "preencode_outside_changed_pixels": changed_outside,
        "preencode_inside_changed_pixels": changed_inside,
        "gaussian_sigma_px": sigma,
        "gaussian_pre_shrink": scale,
        "feather_width_px": feather,
        "fully_blurred_pixels": int(np.count_nonzero(alpha >= 1.0)),
    }


def encode_jpeg(
    image: np.ndarray, source: JpegEncoding, *, mode: str, quality: int, optimize: bool,
) -> tuple[bytes, np.ndarray, JpegEncoding]:
    kwargs = {
        "progressive": source.progressive,
        "optimize": optimize,
        "icc_profile": source.icc_profile,
    }
    if mode == "preserve":
        if source.subsampling not in (0, 1, 2) or sorted(source.quantization) not in ([0], [0, 1]):
            raise ValueError("JPEG does not have supported quantization/sampling for preservation")
        kwargs.update(qtables=source.quantization, subsampling=source.subsampling)
    else:
        kwargs.update(quality=quality, subsampling=source.subsampling if source.subsampling in (0, 1, 2) else 2)
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", **kwargs)
    candidate = buffer.getvalue()
    decoded, encoding = decode_jpeg(candidate)
    if decoded.shape != image.shape:
        raise RuntimeError("Encoded JPEG image dimensions changed")
    if mode == "preserve" and (
        encoding.subsampling != source.subsampling or encoding.quantization != source.quantization
    ):
        raise RuntimeError("Encoded JPEG quantization or chroma sampling changed")
    return candidate, decoded, encoding


def jpeg_outside_metrics(
    source: np.ndarray, decoded: np.ndarray, mask: np.ndarray, origin: tuple[int, int],
) -> dict:
    left, top = origin
    height, width = mask.shape
    outside = np.full(source.shape[:2], 255, dtype=np.uint8)
    outside[top:top + height, left:left + width][mask] = 0
    diff = cv2.absdiff(source, decoded)
    changed = cv2.bitwise_not(cv2.inRange(diff, (0, 0, 0), (0, 0, 0)))
    mask_outside_changed = cv2.countNonZero(cv2.bitwise_and(changed, outside))
    channel_abs_mean = cv2.mean(diff, mask=outside)[:3]
    channel_max = max(cv2.minMaxLoc(channel, mask=outside)[1] for channel in cv2.split(diff))
    outside_count = outside.size - int(np.count_nonzero(mask))
    return {
        "jpeg_outside_abs_mean": sum(channel_abs_mean) / 3.0,
        "jpeg_outside_abs_max": int(channel_max),
        "jpeg_outside_changed_pixels": mask_outside_changed,
        "jpeg_outside_pixels": outside_count,
    }
