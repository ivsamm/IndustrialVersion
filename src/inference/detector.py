from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from .types import Detection

logger = logging.getLogger("inference.detector")


class Detector:
    """Обёртка над Ultralytics YOLO для детекции и многообъектного трекинга."""

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        target_classes: set[str] | None = None,
    ) -> None:
        self.model_path = model_path
        self.confidence = confidence
        self.target_classes = target_classes

        path_obj = Path(model_path)
        if path_obj.parent != Path(".") and not path_obj.exists():
            logger.error("Файл весов модели не найден: %s", model_path)
            raise FileNotFoundError(f"Model weights not found: {model_path}")

        try:
            logger.info("Загрузка модели детекции из '%s'...", model_path)
            self.model = YOLO(model_path)
            logger.info("Модель '%s' успешно загружена", model_path)
        except Exception as exc:
            logger.exception("Ошибка загрузки весов модели '%s': %s", model_path, exc)
            raise RuntimeError(f"Failed to load model weights from '{model_path}': {exc}") from exc

    def _parse_boxes(self, result) -> list[Detection]:
        names = result.names
        detections: list[Detection] = []

        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls.item())
            cls_name = str(names[cls_id])

            if self.target_classes is not None and cls_name not in self.target_classes:
                continue

            conf = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            track_id = int(box.id.item()) if box.id is not None else None

            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    track_id=track_id,
                )
            )

        return detections

    def predict(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(frame, conf=self.confidence, verbose=False)[0]
        return self._parse_boxes(result)

    def track(self, frame: np.ndarray, tracker: str = "bytetrack.yaml") -> list[Detection]:
        result = self.model.track(
            frame,
            conf=self.confidence,
            persist=True,
            tracker=tracker,
            verbose=False,
        )[0]
        return self._parse_boxes(result)