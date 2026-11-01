from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import yaml

from src.capture import FPSMeter, VideoSource
from src.inference import Detection, Detector


def setup_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/application.log", encoding="utf-8"),
        ],
    )


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def draw_detections(frame, detections: list[Detection], fps: float) -> None:
    for det in detections:
        color = (0, 255, 0) if det.class_name == "person" else (255, 165, 0)
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (det.x1, max(15, det.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    cv2.putText(
        frame,
        f"Pipeline FPS: {fps:.1f} | Objects: {len(detections)}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline-детекция людей и транспорта")
    parser.add_argument("--config", default="configs/configuration.yaml")
    parser.add_argument("--source", default=None, help="Переопределить источник видео")
    parser.add_argument("--weights", default=None, help="Переопределить путь к весам модели")
    parser.add_argument("--no-gui", action="store_true", help="Запуск без окна cv2.imshow")
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("run_detector")

    cfg = load_config(args.config)
    cam_cfg = cfg["camera"]
    model_cfg = cfg["model"]

    source = args.source if args.source is not None else cam_cfg["source"]
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    weights_path = args.weights if args.weights is not None else model_cfg["path"]
    confidence = float(model_cfg.get("confidence", 0.5))
    target_classes = set(model_cfg["target_classes"]) if model_cfg.get("target_classes") else None

    detector = Detector(
        model_path=weights_path,
        confidence=confidence,
        target_classes=target_classes,
    )
    fps_meter = FPSMeter(window=30)

    try:
        with VideoSource(
            source=source,
            reconnect_sec=float(cam_cfg.get("reconnect_sec", 2.0)),
        ) as stream:
            frame_idx = 0
            detected_classes: set[str] = set()

            while True:
                frame = stream.read()
                detections = detector.predict(frame)
                fps = fps_meter.tick()
                frame_idx += 1

                for d in detections:
                    detected_classes.add(d.class_name)

                if args.no_gui:
                    if frame_idx % 20 == 0:
                        logger.info(
                            "Кадр #%d | FPS: %.2f | Детекций: %d | Классы в кадре: %s",
                            frame_idx,
                            fps,
                            len(detections),
                            [d.class_name for d in detections],
                        )
                    if frame_idx >= 120:
                        break
                else:
                    draw_detections(frame, detections, fps)
                    cv2.imshow("Industrial Vision - Baseline Detector", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            logger.info(
                "Проверка завершена. Обнаруженные за сессию классы: %s",
                sorted(detected_classes),
            )
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Ошибка выполнения конвейера: %s", exc)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()