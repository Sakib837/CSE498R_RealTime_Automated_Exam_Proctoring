"""Tests for YOLO detector configuration."""

from baseline.detection.yolo_detector import YoloDetector


def test_yolo_confidence_clamped():
    det = YoloDetector(model_name="yolov8n.pt", confidence=5.0)
    assert det.confidence == 1.0
    det2 = YoloDetector(model_name="yolov8n.pt", confidence=-1.0)
    assert det2.confidence == 0.01


def test_yolo_invalid_device_falls_back_to_cpu():
    det = YoloDetector(model_name="yolov8n.pt", device="invalid-gpu")
    assert det.device == "cpu"
