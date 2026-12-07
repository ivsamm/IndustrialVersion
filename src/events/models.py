from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class IncidentEvent:
    """Подтверждённый инцидент нарушения правил промышленной безопасности."""

    timestamp: str
    camera_id: str
    track_id: int
    violation_type: str
    zone_name: str
    confidence: float
    snapshot_path: str | None = None
    id: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)