from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DetectionLatencyMetrics:
    """Метрики задержки от первого появления признака до подтверждения события."""

    class_name: str
    first_seen_frame: int
    confirmed_frame: int
    frames_to_confirm: int
    latency_sec: float
    within_target_5s: bool


class EventLatencyTracker:
    """Отслеживает задержку подтверждения события по номеру кадра и FPS."""

    def __init__(self, target_max_sec: float = 5.0) -> None:
        self.target_max_sec = target_max_sec
        self._first_seen_frame: dict[str, int] = {}
        self._confirmed: dict[str, DetectionLatencyMetrics] = {}

    def update(
        self,
        class_name: str,
        frame_idx: int,
        raw_detected: bool,
        confirmed: bool,
        fps: float,
    ) -> DetectionLatencyMetrics | None:
        if class_name in self._confirmed:
            return self._confirmed[class_name]

        if raw_detected and class_name not in self._first_seen_frame:
            self._first_seen_frame[class_name] = frame_idx

        if confirmed and class_name in self._first_seen_frame:
            start_frame = self._first_seen_frame[class_name]
            delta_frames = max(0, frame_idx - start_frame)
            effective_fps = fps if fps > 0 else 25.0
            latency_sec = round(delta_frames / effective_fps, 3)

            metrics = DetectionLatencyMetrics(
                class_name=class_name,
                first_seen_frame=start_frame,
                confirmed_frame=frame_idx,
                frames_to_confirm=delta_frames,
                latency_sec=latency_sec,
                within_target_5s=latency_sec <= self.target_max_sec,
            )
            self._confirmed[class_name] = metrics
            return metrics

        return None

    def get_report(self) -> dict[str, DetectionLatencyMetrics]:
        return dict(self._confirmed)