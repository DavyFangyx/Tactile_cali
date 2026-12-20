from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from Data_Process.vision.face_blur.image_ops import decode_jpeg, decode_person_mask
from Data_Process.vision.face_blur.inference import InferenceConfig, process_frame
from Data_Process.vision.face_blur.models import Detection


def _encoded(pixels, image_format, **kwargs):
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format=image_format, **kwargs)
    return buffer.getvalue()


class _Models:
    def __init__(self, detections=None):
        self.detections = detections
        self.detection_shapes = []

    def detect(self, crop, threshold):
        self.detection_shapes.append(crop.shape[:2])
        if self.detections is not None:
            return self.detections
        return [Detection(
            (20.0, 15.0, 60.0, 71.0), 0.8,
            np.array([[32, 33], [50, 34], [42, 42], [36, 48], [46, 49]], dtype=np.float32),
        )]

    def segment(self, crop):
        labels = np.zeros(crop.shape[:2], dtype=np.uint8)
        labels[16:70, 22:57] = 2
        labels[38:54, 22:30] = 5  # Visible hand intrudes into one edge.
        labels[16:27, 22:31] = 3  # Hair geometry must not be blurred.
        labels[46:50, 36:47] = 23
        return labels


@pytest.fixture
def frame():
    pixels = np.random.default_rng(15).integers(0, 256, size=(96, 84, 3), dtype=np.uint8)
    mask = np.full(pixels.shape[:2], 255, dtype=np.uint8)
    mask[30:33, 36:40] = 0
    return (
        _encoded(pixels, "JPEG", quality=89, subsampling=1),
        _encoded(mask, "PNG"),
        [0.0, 0.0, 1.0, 1.0],
        InferenceConfig("unused.pt2", "unused.onnx"),
    )


def test_supported_blur_keeps_hand_hair_and_neck_pixels_before_encode(frame):
    models = _Models()
    result = process_frame(models, *frame, diagnostics=True)
    source, metadata = decode_jpeg(frame[0])
    output, final_metadata = decode_jpeg(result.jpeg_bytes)
    info = result.diagnostics
    assert result.skip_reason is None
    assert result.metrics["outside_mask_changed_before_encode"] == 0
    assert result.metrics["preencode_inside_changed_pixels"] > 0
    assert result.metrics["chin_rule"] == "mouth_landmarks"
    assert result.metrics["chin_pixels_removed"] > 0
    assert result.metrics["input_size"] == result.metrics["output_size"] == [84, 96]
    assert output.shape == source.shape
    assert metadata.quantization == final_metadata.quantization
    assert metadata.subsampling == final_metadata.subsampling == 1
    np.testing.assert_array_equal(info.preencode_rgb[42, 25], source[42, 25])
    np.testing.assert_array_equal(info.preencode_rgb[22, 25], source[22, 25])
    np.testing.assert_array_equal(info.preencode_rgb[67, 40], source[67, 40])
    np.testing.assert_array_equal(info.preencode_rgb[31, 38], source[31, 38])
    assert result.metrics["jpeg_outside_abs_max"] > 0


def test_no_detection_retries_and_has_no_candidate(frame):
    models = _Models([])
    result = process_frame(models, *frame)
    assert result.jpeg_bytes is None
    assert result.skip_reason == "no_face_detection"
    assert result.diagnostics is None
    assert models.detection_shapes == [(96, 84), (53, 84)]


def test_no_part_segmentation_never_falls_back_to_face_box(frame):
    class NoFaceParts(_Models):
        def segment(self, crop):
            return np.full(crop.shape[:2], 3, np.uint8)

    result = process_frame(NoFaceParts(), *frame)
    assert result.jpeg_bytes is None
    assert result.skip_reason == "face_parts_overlap_low"


def test_weak_detection_cannot_suppress_rear_face_evidence(frame):
    weak = Detection((20.0, 15.0, 60.0, 71.0), 0.36, None)
    result = process_frame(_Models([weak]), *frame)
    assert result.jpeg_bytes is None
    assert result.skip_reason == "detector_confidence_low"


def test_unreliable_landmarks_preserve_a_rear_face_candidate(frame):
    detection = Detection((20.0, 15.0, 60.0, 71.0), 0.72, None)
    result = process_frame(_Models([detection]), *frame)
    assert result.jpeg_bytes is None
    assert result.skip_reason == "face_landmarks_unreliable"


def test_partial_parse_exposing_both_eyes_is_not_encoded(frame):
    class LowerFaceOnly(_Models):
        def segment(self, crop):
            labels = np.zeros(crop.shape[:2], dtype=np.uint8)
            labels[39:70, 22:57] = 2
            return labels

    result = process_frame(LowerFaceOnly(), *frame, diagnostics=True)
    assert result.jpeg_bytes is None
    assert result.skip_reason == "exposed_face_features_not_covered"
    features = result.metrics["detector_landmark_feature_checks"][0]["features"]
    assert features["left_eye"] == features["right_eye"] == {"exposed": True, "coverage": 0.0}


def test_bad_media_is_not_a_face_skip(frame):
    jpeg, mask, bbox, config = frame
    with pytest.raises(ValueError, match="JPEG"):
        process_frame(_Models(), jpeg[:-8], mask, bbox, config)
    with pytest.raises(ValueError, match="JPEG"):
        process_frame(_Models(), jpeg[:-500] + b"\xff\xd9", mask, bbox, config)
    with pytest.raises(ValueError, match="Human mask PNG"):
        process_frame(_Models(), jpeg, _encoded(np.full((96, 84), 128, np.uint8), "PNG"), bbox, config)
    with pytest.raises(ValueError, match="PNG"):
        process_frame(_Models(), jpeg, mask[:-20], bbox, config)
    with pytest.raises(ValueError, match="aligned"):
        decode_person_mask(mask, (84, 96))
    with pytest.raises(ValueError, match="bbox"):
        process_frame(_Models(), jpeg, mask, [0, 0, -1, 1], config)


def test_non_preservation_mode_validates_candidate(frame):
    jpeg, mask, bbox, config = frame
    result = process_frame(_Models(), jpeg, mask, bbox, replace(config, jpeg_mode="quality"))
    assert result.jpeg_bytes is not None
    assert not result.metrics["jpeg_quantization_preserved"]


class _SecondModels(_Models):
    def detect_at(self, crop, threshold, side):
        return self.detect(crop, threshold)


def test_second_pass_accepts_nose_and_mouth_without_filling_eye_region(frame):
    from Data_Process.vision.face_blur.second_pass import SecondPassConfig, process_frame as second_pass

    class LowerFaceOnly(_SecondModels):
        def segment(self, crop):
            labels = np.zeros(crop.shape[:2], dtype=np.uint8)
            labels[39:70, 22:57] = 2
            labels[46:52, 36:47] = 23
            return labels

    jpeg, mask, bbox, _ = frame
    config = SecondPassConfig("unused.pt2", "unused.onnx")
    result = second_pass(
        LowerFaceOnly(), jpeg, mask, bbox, config, diagnostics=True,
        prior_skip_reason="exposed_face_features_not_covered",
    )
    assert result.skip_reason is None
    assert result.metrics["covered_feature_regions"] == ["nose", "mouth"]
    assert result.metrics["uncovered_visible_feature_regions"] == ["left_eye", "right_eye"]
    assert result.metrics["partial_feature_coverage"] and result.metrics["admitted_by_feature_count"]
    assert result.metrics["outside_mask_changed_before_encode"] == 0
    np.testing.assert_array_equal(result.diagnostics.preencode_rgb[:38], decode_jpeg(jpeg)[0][:38])


def test_second_pass_rejects_overlapping_feature_neighborhoods():
    from Data_Process.vision.face_blur.second_pass import _feature_count

    detection = Detection(
        (20.0, 15.0, 60.0, 71.0), 0.8,
        np.array([[40, 35], [41, 35], [42, 42], [40, 50], [42, 50]], dtype=np.float32),
    )
    features = {
        "left_eye": {"exposed": True, "coverage": 1.0},
        "right_eye": {"exposed": True, "coverage": 1.0},
        "nose": {"exposed": True, "coverage": 0.0},
        "mouth": {"exposed": False, "coverage": 1.0},
    }
    passed, audit = _feature_count(detection, features)
    assert not passed and audit["distinct_covered_pair"] == []
    assert audit["unassessable_feature_regions"] == ["mouth"]


def test_second_pass_translates_head_crop_and_kps():
    from Data_Process.vision.face_blur.second_pass import _detect_crop

    class ShapeRecorder(_SecondModels):
        def detect_at(self, crop, threshold, side):
            assert crop.shape == (68, 59, 3)
            assert threshold == 0.23 and side == 960
            return [Detection(
                (20.0, 15.0, 60.0, 71.0), 0.8,
                np.array([[32, 33], [50, 34], [42, 42], [36, 48], [46, 49]], dtype=np.float32),
            )]

    detector = ShapeRecorder()
    box = (11, 13, 70, 81)
    detection = _detect_crop(detector, np.zeros((96, 84, 3), dtype=np.uint8), box, 0.23, 960)[0]
    assert detection.box == (31.0, 28.0, 71.0, 84.0)
    assert list(detection.landmarks[0]) == [43.0, 46.0]


def test_second_pass_fallback_keeps_geometry_gate(frame):
    from Data_Process.vision.face_blur.second_pass import SecondPassConfig, process_frame as second_pass

    class FallbackModels(_SecondModels):
        fallback_count = 0

        def segment(self, crop):
            return np.zeros(crop.shape[:2], dtype=np.uint8)

        def segment_fallback(self, crop):
            self.fallback_count += 1
            return super().segment(crop)

    jpeg, mask, bbox, _ = frame
    config = SecondPassConfig("unused.pt2", "unused.onnx", fallback_segmentation_model="unused2.pt2")
    models = FallbackModels()
    result = second_pass(models, jpeg, mask, bbox, config, prior_skip_reason="face_parts_overlap_low")
    assert result.jpeg_bytes
    assert result.metrics["segmentation_source"] == "sapiens_lite_0_6b"
    assert [r["accepted"] for r in result.metrics["segmentation_attempts"]] == [0, 1]
    assert models.fallback_count == 1

    rear_models = FallbackModels([Detection((20.0, 15.0, 60.0, 71.0), 0.8, None)])
    result = second_pass(rear_models, jpeg, mask, bbox, config, prior_skip_reason="face_landmarks_unreliable")
    assert not result.jpeg_bytes and result.skip_reason == "face_landmarks_unreliable"
    assert rear_models.fallback_count == 0


def test_second_pass_rejects_face_neck_without_facial_entity_support():
    from Data_Process.vision.face_blur.second_pass import _feature_count

    detection = Detection(
        (20.0, 15.0, 60.0, 71.0), 0.56,
        np.array([[40, 35], [41, 35], [42, 42], [37, 50], [42, 50]], dtype=np.float32),
    )
    features = {
        "left_eye": {"exposed": True, "coverage": 1.0},
        "right_eye": {"exposed": True, "coverage": 1.0},
        "nose": {"exposed": False, "coverage": 0.0},
        "mouth": {"exposed": True, "coverage": 1.0, "mouth_part_pixels": 0, "mouth_part_coverage": 0.0},
    }
    passed, audit = _feature_count(detection, features)
    assert not passed and audit["feature_reject_reason"] == "facial_entity_unconfirmed"
    assert audit["distinct_covered_pair"] == ["left_eye", "mouth"]
    features["mouth"].update(mouth_part_pixels=5, mouth_part_coverage=0.18)
    passed, audit = _feature_count(detection, features)
    assert passed and audit["facial_entity_evidence"] == ["supported_mouth_parts"]


def test_second_pass_fallback_lower_face_needs_mouth_parts(frame):
    from Data_Process.vision.face_blur.second_pass import SecondPassConfig, process_frame as second_pass

    class LowerFaceFallback(_SecondModels):
        def segment(self, crop):
            return np.zeros(crop.shape[:2], dtype=np.uint8)

        def segment_fallback(self, crop):
            labels = np.zeros(crop.shape[:2], dtype=np.uint8)
            labels[39:70, 22:57] = 2
            if self.include_mouth:
                labels[46:52, 36:47] = 23
            return labels

    jpeg, mask, bbox, _ = frame
    config = SecondPassConfig("unused.pt2", "unused.onnx", fallback_segmentation_model="fallback.pt2")
    models = LowerFaceFallback()
    models.include_mouth = False
    result = second_pass(models, jpeg, mask, bbox, config, prior_skip_reason="face_parts_overlap_low")
    assert result.skip_reason == "facial_entity_unconfirmed"
    models.include_mouth = True
    result = second_pass(models, jpeg, mask, bbox, config, prior_skip_reason="face_parts_overlap_low")
    assert result.jpeg_bytes
    assert result.metrics["covered_feature_regions"] == ["nose", "mouth"]


def test_second_pass_head_shoulders_rejects_clustered_face_neck_landmarks(frame):
    from Data_Process.vision.face_blur.second_pass import SecondPassConfig, process_frame as second_pass

    class HeadShouldersModels(_SecondModels):
        def detect_at(self, crop, threshold, side):
            if crop.shape[0] == 96:
                return []
            return [Detection(
                (20.0, 15.0, 60.0, 66.0), 0.555,
                np.array([[39, 33], [41, 34], [42, 42], [38, 48], [44, 49]], dtype=np.float32),
            )]

        def segment(self, crop):
            labels = np.zeros(crop.shape[:2], dtype=np.uint8)
            labels[16:70, 22:57] = 2
            return labels

    jpeg, mask, bbox, _ = frame
    config = SecondPassConfig("unused.pt2", "unused.onnx")
    result = second_pass(
        HeadShouldersModels(), jpeg, mask, bbox, config, diagnostics=True,
        prior_skip_reason="detector_confidence_low",
    )
    assert result.skip_reason == "facial_entity_unconfirmed"
    assert result.metrics["detector_source"] == "head_shoulders_multiscale"
    audit = result.metrics["detector_landmark_feature_checks"][0]["features"]["round2_feature_policy"]
    assert audit["covered_feature_regions"] == ["left_eye", "right_eye", "nose", "mouth"]
    assert audit["facial_entity_evidence"] == ["supported_nose"]


@pytest.mark.parametrize(
    ("base", "contrast", "expected_reason"),
    [(8, 4, "face_support_low_visibility"), (64, 4, "too_few_resolvable_face_regions"), (8, 20, None)],
)
def test_second_pass_checks_whole_face_then_local_feature_visibility(frame, base, contrast, expected_reason):
    from Data_Process.vision.face_blur.second_pass import SecondPassConfig, process_frame as second_pass

    y, x = np.indices((96, 84))
    gray = (base + contrast * ((x // 2 + y // 2) % 2)).astype(np.uint8)
    pixels = np.repeat(gray[..., None], 3, axis=2)
    jpeg = _encoded(pixels, "JPEG", quality=100, subsampling=0)
    _, mask, bbox, _ = frame
    config = SecondPassConfig("unused.pt2", "unused.onnx")
    result = second_pass(
        _SecondModels(), jpeg, mask, bbox, config,
        prior_skip_reason="face_parts_overlap_low",
    )
    assert result.skip_reason == expected_reason
    assert bool(result.jpeg_bytes) == (expected_reason is None)
    assert (result.metrics["face_support_gray_p85"] < 32) == (base == 8)
    assert (result.metrics["face_support_sobel_p80"] < 5.0) == (contrast == 4)


def test_second_pass_counts_both_textured_eye_patches_as_one_region():
    from Data_Process.vision.face_blur.second_pass import _localized_feature_visibility

    gray = np.full((96, 84), 40, dtype=np.uint8)
    yy, xx = np.indices((12, 12))
    texture = (20 + 150 * ((xx // 2 + yy // 2) % 2)).astype(np.uint8)
    gray[27:39, 26:38] = texture
    gray[28:40, 44:56] = texture
    image = np.repeat(gray[..., None], 3, axis=2)
    detection = Detection(
        (20.0, 15.0, 60.0, 71.0), 0.8,
        np.array([[32, 33], [50, 34], [42, 43], [36, 48], [46, 49]], dtype=np.float32),
    )
    pair, evidence = _localized_feature_visibility(
        image, (0, 0, 84, 96), np.ones_like(gray, dtype=bool), detection,
        ["left_eye", "right_eye", "nose", "mouth"],
    )
    assert not pair
    assert evidence["left_eye"]["verified"] and evidence["right_eye"]["verified"]
    assert not evidence["nose"]["verified"] and not evidence["mouth"]["verified"]


def test_second_pass_rejects_one_direction_eye_texture_even_with_a_resolved_nose():
    from Data_Process.vision.face_blur.second_pass import _localized_feature_visibility

    gray = np.full((96, 84), 40, dtype=np.uint8)
    yy, xx = np.indices((12, 12))
    gray[27:39, 26:38] = 20 + 150 * ((yy // 2) % 2)
    gray[38:50, 36:48] = 20 + 150 * ((xx // 2 + yy // 2) % 2)
    image = np.repeat(gray[..., None], 3, axis=2)
    detection = Detection(
        (20.0, 15.0, 60.0, 71.0), 0.8,
        np.array([[32, 33], [50, 34], [42, 44], [36, 50], [46, 51]], dtype=np.float32),
    )
    pair, evidence = _localized_feature_visibility(
        image, (0, 0, 84, 96), np.ones_like(gray, dtype=bool), detection, ["left_eye", "nose"],
    )
    assert not pair
    assert evidence["nose"]["verified"]
    eye = evidence["left_eye"]
    assert eye["contrast_p90_minus_p10"] >= 16.0 and eye["axis_sobel_p80"] >= 4.0
    assert eye["weak_direction_gradient_rms"] < 3.0 and not eye["verified"]
