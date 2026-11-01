from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import yaml

from src.capture import FPSMeter, VideoSource


def setup_logging() -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/camera.log", encoding="utf-8"),
        ],
    )


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка модуля VideoSource и FPSMeter")
    parser.add_argument(
        "--config",
        default="configs/configuration.yaml",
        help="Путь к YAML-конфигурации",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Переопределить источник видео (путь к файлу, индекс камеры или URL)",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Запуск без окна cv2.imshow (для headless/SSH-режима)",
    )
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger("run_capture")

    cfg = load_config(args.config)
    cam_cfg = cfg["camera"]

    source = args.source if args.source is not None else cam_cfg["source"]
    # Если передан строковый индекс веб-камеры (например, "0"), приводим к int
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    reconnect_sec = float(cam_cfg.get("reconnect_sec", 2.0))
    fps_meter = FPSMeter(window=30)

    try:
        with VideoSource(source=source, reconnect_sec=reconnect_sec, max_retries=3) as stream:
            frame_idx = 0
            while True:
                frame = stream.read()
                fps = fps_meter.tick()
                frame_idx += 1

                if args.no_gui:
                    if frame_idx % 30 == 0:
                        logger.info("Кадр #%d | Текущий FPS: %.2f", frame_idx, fps)
                    if frame_idx >= 150:
                        break
                else:
                    cv2.putText(
                        frame,
                        f"FPS: {fps:.1f}",
                        (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 0),
                        2,
                    )
                    cv2.imshow(f"Industrial Vision - {cam_cfg['id']}", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except RuntimeError as exc:
        logger.error("Аварийное завершение работы с потоком: %s", exc)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()