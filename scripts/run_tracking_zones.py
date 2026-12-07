from __future__ import annotations

import argparse
import cv2
import yaml

from src.capture.video_capture import FPSMeter, VideoSource
from src.inference.detector import Detector
from src.tracking.ppe_matcher import match_ppe_to_persons
from src.zones.geometry import LineCounter, PolygonZone


def main() -> None:
    parser = argparse.ArgumentParser(description="Трекинг людей, контроль СИЗ и полигоны ROI")
    parser.add_argument("--config", default="configs/configuration.yaml")
    parser.add_argument("--source", default=None, help="Путь к видеофайлу или индекс камеры")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    source = args.source if args.source is not None else cfg["camera"]["source"]
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    base_detector = Detector(
        model_path=cfg["model"]["path"],
        confidence=cfg["model"]["confidence"],
        target_classes=set(cfg["model"]["target_classes"]),
    )
    ppe_detector = Detector(
        model_path=cfg["ppe_model"]["path"],
        confidence=cfg["ppe_model"]["confidence"],
        target_classes=set(cfg["ppe_model"]["target_classes"]),
    )

    restricted_zone = PolygonZone("restricted_zone", cfg["zones"]["restricted_zone"])
    line_cfg = cfg["zones"]["counting_line"]
    line_counter = LineCounter(line_cfg["start"], line_cfg["end"])
    fps_meter = FPSMeter()

    try:
        with VideoSource(source=source, reconnect_sec=cfg["camera"]["reconnect_sec"]) as cap:
            while True:
                try:
                    frame = cap.read()
                except RuntimeError:
                    # Видеофайл закончился или поток закрыт
                    break

                fps = fps_meter.tick()
                h, w = frame.shape[:2]

                # 1. Трекинг людей и техники
                base_dets = base_detector.track(frame)
                persons = [d for d in base_dets if d.class_name == "person"]

                # 2. Детекция СИЗ и привязка к людям
                ppe_dets = ppe_detector.predict(frame)
                tracked_people = match_ppe_to_persons(persons, ppe_dets)

                # 3. Отрисовка опасной зоны и линии подсчёта
                poly = restricted_zone.to_pixel_polygon(w, h)
                cv2.polylines(frame, [poly], isClosed=True, color=(0, 165, 255), thickness=2)

                p1, p2 = line_counter.get_pixel_points(w, h)
                cv2.line(frame, p1, p2, (255, 200, 0), 2)

                # 4. Проверка попадания в зону ROI и пересечения линии
                for tp in tracked_people:
                    foot = tp.person.foot_point
                    tp.in_restricted_zone = restricted_zone.contains(foot, w, h)
                    line_counter.update(tp.person.track_id, foot, w, h)

                    missing = []
                    if not tp.has_helmet:
                        missing.append("NO_HELMET")
                    if not tp.has_vest:
                        missing.append("NO_VEST")

                    violation = tp.in_restricted_zone and bool(missing)
                    color = (0, 0, 255) if violation else (0, 220, 0)
                    status = ",".join(missing) if missing else "PPE_OK"
                    label = f"ID:{tp.person.track_id} {status}"

                    cv2.rectangle(
                        frame,
                        (tp.person.x1, tp.person.y1),
                        (tp.person.x2, tp.person.y2),
                        color,
                        2,
                    )
                    cv2.circle(frame, foot, 4, color, -1)
                    cv2.putText(
                        frame,
                        label,
                        (tp.person.x1, max(20, tp.person.y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f} | IN: {line_counter.in_count} | OUT: {line_counter.out_count}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("Industrial Vision - Tracking & ROI", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()