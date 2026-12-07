from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from src.inference.types import TrackedPerson

from .models import IncidentEvent

logger = logging.getLogger("events.rule_engine")


class RuleEngine:
    """Движок генерации инцидентов с временной фильтрацией (N из M) и cooldown."""

    def __init__(
        self,
        camera_id: str,
        temporal_n: int = 3,
        temporal_m: int = 5,
        cooldown_sec: float = 10.0,
        zone_name: str = "restricted_zone",
    ) -> None:
        if temporal_n > temporal_m or temporal_n <= 0:
            raise ValueError("Требуется условие: 0 < temporal_n <= temporal_m")

        self.camera_id = camera_id
        self.temporal_n = temporal_n
        self.temporal_m = temporal_m
        self.cooldown_sec = cooldown_sec
        self.zone_name = zone_name

        # Ключ: (track_id, violation_type) -> окно из M последних кадров (1 = нарушение, 0 = норма)
        self._history: dict[tuple[int, str], deque[int]] = defaultdict(
            lambda: deque(maxlen=self.temporal_m)
        )
        # Ключ: (track_id, violation_type) -> монотонное время последнего срабатывания
        self._last_triggered: dict[tuple[int, str], float] = {}

    def _classify_violation(self, tp: TrackedPerson) -> str | None:
        if not tp.in_restricted_zone:
            return None

        missing: list[str] = []
        if not tp.has_helmet:
            missing.append("NO_HELMET")
        if not tp.has_vest:
            missing.append("NO_VEST")

        return ",".join(missing) if missing else None

    def evaluate(
        self,
        tracked_people: list[TrackedPerson],
        now_mono: float | None = None,
    ) -> list[tuple[IncidentEvent, TrackedPerson]]:
        """
        Проверяет список людей на текущем кадре и возвращает пары (IncidentEvent, TrackedPerson)
        для всех подтверждённых новых инцидентов.
        """
        current_mono = now_mono if now_mono is not None else time.monotonic()
        triggered: list[tuple[IncidentEvent, TrackedPerson]] = []
        active_keys: set[tuple[int, str]] = set()

        for tp in tracked_people:
            track_id = tp.person.track_id
            if track_id is None:
                continue

            violation_type = self._classify_violation(tp)
            if violation_type is None:
                # Человек вышел из зоны или надел СИЗ — обновляем нулями существующие окна этого track_id
                for key, window in self._history.items():
                    if key[0] == track_id:
                        window.append(0)
                continue

            key = (track_id, violation_type)
            active_keys.add(key)

            # Сбрасываем другие комбинации нарушений этого же track_id, если статус изменился
            for other_key, window in self._history.items():
                if other_key[0] == track_id and other_key != key:
                    window.append(0)

            window = self._history[key]
            window.append(1)

            if sum(window) < self.temporal_n:
                continue

            last_ts = self._last_triggered.get(key)
            if last_ts is not None and (current_mono - last_ts) < self.cooldown_sec:
                continue

            self._last_triggered[key] = current_mono
            event = IncidentEvent(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                camera_id=self.camera_id,
                track_id=track_id,
                violation_type=violation_type,
                zone_name=self.zone_name,
                confidence=round(tp.person.confidence, 3),
            )
            logger.warning(
                "Зафиксирован инцидент: camera=%s track_id=%d type=%s zone=%s",
                event.camera_id,
                event.track_id,
                event.violation_type,
                event.zone_name,
            )
            triggered.append((event, tp))

        # Добавляем 0 в окна объектов, которые не попали в текущий кадр
        active_track_ids = {tp.person.track_id for tp in tracked_people if tp.person.track_id is not None}
        for key, window in self._history.items():
            if key[0] not in active_track_ids and key not in active_keys:
                window.append(0)

        return triggered