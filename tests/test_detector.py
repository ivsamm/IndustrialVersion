import pytest

from src.inference import Detection, Detector


def test_missing_weights_raises_file_not_found():
    with pytest.raises(FileNotFoundError, match="Model weights not found"):
        Detector(model_path="models/non_existent_weights.pt")


def test_detection_dataclass_properties():
    det = Detection(
        class_id=0,
        class_name="person",
        confidence=0.88,
        x1=100,
        y1=50,
        x2=200,
        y2=250,
    )
    assert det.center == (150, 150)
    assert det.height == 200
    assert det.to_dict()["class_name"] == "person"