from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Detection:
    """Унифицированный формат результата детекции объекта."""

    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    def to_dict(self) -> dict:
        return asdict(self)