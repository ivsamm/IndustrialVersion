from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from .types import Detection

logger = logging.getLogger("inference.detector")


class Detector:
    """Обёртка над Ultralytics YOLO, возвращающая список объектов Detection."""

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.5,
        target_classes: set[str] | None = None,
    ) -> None:
        self.model_path = model_path
        self.confidence = confidence
        self.target_classes = target_classes

        # Если указан локальный путь (например, models/yolo11n.pt), проверяем его наличие,
        # но разрешаем стандартные имена моделей Ultralytics для автозагрузки.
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

    def predict(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(frame, conf=self.confidence, verbose=False)[0]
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
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

        return detections