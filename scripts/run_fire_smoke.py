from __future__ import annotations

import argparse
import logging

import cv2
import yaml

from src.capture.video_capture import FPSMeter, VideoSource
from src.events.latency import EventLatencyTracker
from src.events.temporal import TemporalConfirm
from src.inference.detector import Detector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fire_smoke")


def main() -> None:
    parser = argparse.ArgumentParser(description="Этап 7: детекция smoke/fire с TemporalConfirm и замером задержки")
    parser.add_argument("--config", default="configs/configuration.yaml")
    parser.add_argument("--source", required=True, help="Путь к видеофайлу (дым/огонь или hard negative) или индекс камеры")
    parser.add_argument("--headless", action="store_true", help="Запуск без окна OpenCV")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    fs_cfg = cfg["fire_smoke_model"]

    detector = Detector(
        model_path=fs_cfg["path"],
        confidence=fs_cfg["confidence"],
        target_classes=set(fs_cfg["target_classes"]),
    )

    n = int(fs_cfg["temporal_n"])
    m = int(fs_cfg["temporal_m"])
    confirms = {
        "fire": TemporalConfirm(n=n, m=m),
        "smoke": TemporalConfirm(n=n, m=m),
    }
    latency_tracker = EventLatencyTracker(target_max_sec=5.0)
    fps_meter = FPSMeter()

    frame_idx = 0
    video_fps = 25.0
    confirmed_counts = {"fire": 0, "smoke": 0}
    raw_counts = {"fire": 0, "smoke": 0}

    try:
        with VideoSource(source=source, reconnect_sec=cfg["camera"]["reconnect_sec"]) as cap:
            raw_fps = cap.cap.get(cv2.CAP_PROP_FPS) if cap.cap is not None else 0.0
            if raw_fps and raw_fps > 1.0:
                video_fps = float(raw_fps)

            while True:
                try:
                    frame = cap.read()
                except RuntimeError:
                    break

                frame_idx += 1
                runtime_fps = fps_meter.tick()
                detections = detector.predict(frame)

                detected_classes = {d.class_name for d in detections}

                for cls_name in ("fire", "smoke"):
                    is_present = cls_name in detected_classes
                    if is_present:
                        raw_counts[cls_name] += 1

                    is_confirmed = confirms[cls_name].update(is_present)
                    if is_confirmed:
                        confirmed_counts[cls_name] += 1

                    metrics = latency_tracker.update(
                        class_name=cls_name,
                        frame_idx=frame_idx,
                        raw_detected=is_present,
                        confirmed=is_confirmed,
                        fps=video_fps,
                    )
                    if metrics is not None and is_confirmed and confirmed_counts[cls_name] == 1:
                        logger.warning(
                            "ПОДТВЕРЖДЕНО СОБЫТИЕ %s_detected | кадр=%d | задержка=%.3f с (%d кадров) | целевой порог <=5с: %s",
                            cls_name,
                            metrics.confirmed_frame,
                            metrics.latency_sec,
                            metrics.frames_to_confirm,
                            "PASS" if metrics.within_target_5s else "FAIL",
                        )

                if not args.headless:
                    for det in detections:
                        color = (0, 69, 255) if det.class_name == "fire" else (180, 180, 180)
                        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
                        cv2.putText(
                            frame,
                            f"{det.class_name} {det.confidence:.2f}",
                            (det.x1, max(20, det.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2,
                        )

                    fire_status = f"FIRE: {confirms['fire'].hits}/{m}"
                    smoke_status = f"SMOKE: {confirms['smoke'].hits}/{m}"
                    cv2.putText(
                        frame,
                        f"FPS: {runtime_fps:.1f} | {fire_status} | {smoke_status}",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imshow("Industrial Vision - Fire & Smoke (Stage 7)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        if not args.headless:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        print("\n=== ИТОГИ ПРОВЕРКИ ЭТАПА 7 ===")
        print(f"Обработано кадров: {frame_idx} (FPS источника: {video_fps:.1f})")
        print(f"Одиночных срабатываний (до фильтра): {raw_counts}")
        print(f"Подтверждённых кадров (после TemporalConfirm {n}/{m}): {confirmed_counts}")
        for cls_name, m_info in latency_tracker.get_report().items():
            print(
                f"Задержка [{cls_name}]: {m_info.latency_sec:.3f} с "
                f"(кадры {m_info.first_seen_frame} -> {m_info.confirmed_frame}), "
                f"<= 5.0 с: {m_info.within_target_5s}"
            )


if __name__ == "__main__":
    main()