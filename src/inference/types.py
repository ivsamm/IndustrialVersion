from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Detection:
    """Унифицированный формат результата детекции/трекинга объекта."""

    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    track_id: int | None = None

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def foot_point(self) -> tuple[int, int]:
        """Опорная точка объекта на плоскости пола (середина нижней грани бокса)."""
        return ((self.x1 + self.x2) // 2, self.y2)

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrackedPerson:
    """Человек с присвоенным track_id и статусом наличия СИЗ."""

    person: Detection
    has_helmet: bool = False
    has_vest: bool = False
    has_goggles: bool = False
    helmet_conf: float = 0.0
    vest_conf: float = 0.0
    in_restricted_zone: bool = False