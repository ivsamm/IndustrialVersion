from __future__ import annotations

from collections import deque


class TemporalConfirm:
    """Временное подтверждение нестабильных классов (минимум N детекций в последних M кадрах)."""

    def __init__(self, n: int = 3, m: int = 5) -> None:
        if n <= 0 or m <= 0 or n > m:
            raise ValueError("Требуется условие: 0 < n <= m")
        self.n = n
        self.m = m
        self.window: deque[bool] = deque(maxlen=m)

    def update(self, detected: bool) -> bool:
        self.window.append(bool(detected))
        return len(self.window) == self.window.maxlen and sum(self.window) >= self.n

    @property
    def hits(self) -> int:
        return sum(self.window)

    def reset(self) -> None:
        self.window.clear()