from __future__ import annotations

import logging
import time
from collections import deque

import cv2
import numpy as np

logger = logging.getLogger("camera.capture")


class VideoSource:
    """Модуль получения кадров с поддержкой автоматического переподключения."""

    def __init__(
        self,
        source: str | int,
        reconnect_sec: float = 2.0,
        max_retries: int = 3,
    ) -> None:
        self.source = source
        self.reconnect_sec = reconnect_sec
        self.max_retries = max_retries
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        if self.cap is not None:
            self.cap.release()

        logger.info("Открытие видеоисточника: %s", self.source)
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            logger.error("Не удалось открыть видеоисточник: %s", self.source)
            raise RuntimeError(f"Cannot open video source: {self.source}")

        logger.info("Видеоисточник успешно подключён: %s", self.source)

    def read(self) -> np.ndarray:
        if self.cap is None or not self.cap.isOpened():
            self.open()

        ok, frame = self.cap.read()
        if ok and frame is not None:
            return frame

        logger.warning(
            "Потерян видеопоток от источника '%s'. Попытка восстановления...",
            self.source,
        )

        for attempt in range(1, self.max_retries + 1):
            logger.info(
                "Повторное подключение (%d/%d) через %.1f с...",
                attempt,
                self.max_retries,
                self.reconnect_sec,
            )
            time.sleep(self.reconnect_sec)
            try:
                self.open()
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    logger.info(
                        "Видеопоток восстановлен на попытке %d/%d",
                        attempt,
                        self.max_retries,
                    )
                    return frame
            except RuntimeError as exc:
                logger.warning("Попытка %d не удалась: %s", attempt, exc)

        logger.critical(
            "Видеопоток '%s' недоступен после %d попыток восстановления",
            self.source,
            self.max_retries,
        )
        raise RuntimeError(
            f"Video stream '{self.source}' is unavailable after {self.max_retries} reconnect attempts"
        )

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Видеоисточник '%s' закрыт", self.source)

    def __enter__(self) -> VideoSource:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class FPSMeter:
    """Расчёт скользящего FPS по окну последних кадров."""

    def __init__(self, window: int = 30) -> None:
        self.times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        now = time.perf_counter()
        self.times.append(now)
        if len(self.times) < 2:
            return 0.0
        dt = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / dt if dt > 0 else 0.0