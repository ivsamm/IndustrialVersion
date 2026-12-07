from __future__ import annotations

from src.inference.types import Detection, TrackedPerson


def _point_in_box(px: int, py: int, x1: int, y1: int, x2: int, y2: int) -> bool:
    return x1 <= px <= x2 and y1 <= py <= y2


def match_ppe_to_persons(
    persons: list[Detection],
    ppe_detections: list[Detection],
) -> list[TrackedPerson]:
    """Привязывает найденные элементы СИЗ (helmet, vest, goggles) к боксам людей."""
    helmets = [d for d in ppe_detections if d.class_name == "helmet"]
    vests = [d for d in ppe_detections if d.class_name == "vest"]
    goggles = [d for d in ppe_detections if d.class_name == "goggles"]

    tracked_people: list[TrackedPerson] = []

    for person in persons:
        h = person.height
        w = person.width
        pad_x = int(w * 0.1)

        # Область головы (верхние 35% + небольшой допуск над головой)
        head_y1 = person.y1 - int(h * 0.1)
        head_y2 = person.y1 + int(h * 0.35)

        # Область торса (от 20% до 75% высоты бокса человека)
        torso_y1 = person.y1 + int(h * 0.20)
        torso_y2 = person.y1 + int(h * 0.75)

        best_helmet = max(
            (
                det.confidence
                for det in helmets
                if _point_in_box(*det.center, person.x1 - pad_x, head_y1, person.x2 + pad_x, head_y2)
            ),
            default=0.0,
        )

        best_vest = max(
            (
                det.confidence
                for det in vests
                if _point_in_box(*det.center, person.x1 - pad_x, torso_y1, person.x2 + pad_x, torso_y2)
            ),
            default=0.0,
        )

        has_goggles = any(
            _point_in_box(*det.center, person.x1 - pad_x, head_y1, person.x2 + pad_x, head_y2)
            for det in goggles
        )

        tracked_people.append(
            TrackedPerson(
                person=person,
                has_helmet=best_helmet > 0.0,
                has_vest=best_vest > 0.0,
                has_goggles=has_goggles,
                helmet_conf=best_helmet,
                vest_conf=best_vest,
            )
        )

    return tracked_people