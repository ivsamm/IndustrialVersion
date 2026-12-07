from __future__ import annotations

import cv2
import numpy as np


class PolygonZone:
    """Полигональная опасная зона (ROI) в нормализованных координатах [0..1]."""

    def __init__(self, name: str, normalized_points: list[list[float]]) -> None:
        self.name = name
        self.normalized_points = normalized_points

    def to_pixel_polygon(self, frame_width: int, frame_height: int) -> np.ndarray:
        pts = [
            [int(x * frame_width), int(y * frame_height)]
            for x, y in self.normalized_points
        ]
        return np.array(pts, dtype=np.int32)

    def contains(self, point: tuple[int, int], frame_width: int, frame_height: int) -> bool:
        polygon = self.to_pixel_polygon(frame_width, frame_height)
        result = cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False)
        return result >= 0


class LineCounter:
    """Подсчёт пересечений виртуальной линии объектами по их track_id."""

    def __init__(self, start_norm: list[float], end_norm: list[float]) -> None:
        self.start_norm = start_norm
        self.end_norm = end_norm
        self._last_side: dict[int, float] = {}
        self.in_count: int = 0
        self.out_count: int = 0

    def get_pixel_points(
        self, frame_width: int, frame_height: int
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        p1 = (int(self.start_norm[0] * frame_width), int(self.start_norm[1] * frame_height))
        p2 = (int(self.end_norm[0] * frame_width), int(self.end_norm[1] * frame_height))
        return p1, p2

    def update(
        self,
        track_id: int | None,
        point: tuple[int, int],
        frame_width: int,
        frame_height: int,
    ) -> str | None:
        """Возвращает 'in', 'out' при пересечении линии или None."""
        if track_id is None:
            return None

        p1, p2 = self.get_pixel_points(frame_width, frame_height)
        # Знак векторного произведения определяет сторону относительно направленного отрезка p1 -> p2
        side = (p2[0] - p1[0]) * (point[1] - p1[1]) - (p2[1] - p1[1]) * (point[0] - p1[0])

        if side == 0:
            return None

        prev_side = self._last_side.get(track_id)
        self._last_side[track_id] = side

        if prev_side is None:
            return None

        if prev_side < 0 and side > 0:
            self.in_count += 1
            return "in"
        if prev_side > 0 and side < 0:
            self.out_count += 1
            return "out"

        return None