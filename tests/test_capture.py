import pytest

from src.capture import FPSMeter, VideoSource


def test_invalid_source_raises_runtime_error():
    src = VideoSource(source="data/non_existent_video.mp4", reconnect_sec=0.1, max_retries=1)
    with pytest.raises(RuntimeError, match="Cannot open video source"):
        src.open()


def test_fps_meter_returns_positive_value():
    meter = FPSMeter(window=5)
    assert meter.tick() == 0.0
    fps = meter.tick()
    assert fps > 0.0