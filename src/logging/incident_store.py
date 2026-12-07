from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import cv2
import numpy as np

from src.events.models import IncidentEvent
from src.inference.types import TrackedPerson

logger = logging.getLogger("logging.incident_store")


class IncidentStore:
    """Хранилище инцидентов в SQLite с сохранением кадров-доказательств."""

    def __init__(
        self,
        db_path: str = "data/incidents.db",
        snapshots_dir: str = "data/snapshots",
    ) -> None:
        self.db_path = Path(db_path)
        self.snapshots_dir = Path(snapshots_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    violation_type TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    snapshot_path TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_timestamp ON incidents(timestamp DESC)"
            )

    def _save_snapshot(
        self,
        frame: np.ndarray,
        event: IncidentEvent,
        tp: TrackedPerson,
    ) -> str:
        annotated = frame.copy()
        p = tp.person
        cv2.rectangle(annotated, (p.x1, p.y1), (p.x2, p.y2), (0, 0, 255), 3)
        cv2.putText(
            annotated,
            f"ID:{p.track_id} {event.violation_type}",
            (p.x1, max(25, p.y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )

        safe_ts = event.timestamp.replace(":", "-").replace("+", "_")
        filename = f"{safe_ts}_{event.camera_id}_id{event.track_id}.jpg"
        out_path = self.snapshots_dir / filename
        cv2.imwrite(str(out_path), annotated)
        return str(out_path)

    def save_incident(
        self,
        event: IncidentEvent,
        frame: np.ndarray | None = None,
        tp: TrackedPerson | None = None,
    ) -> IncidentEvent:
        if frame is not None and tp is not None:
            event.snapshot_path = self._save_snapshot(frame, event, tp)

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO incidents (
                    timestamp, camera_id, track_id, violation_type, zone_name, confidence, snapshot_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.timestamp,
                    event.camera_id,
                    event.track_id,
                    event.violation_type,
                    event.zone_name,
                    event.confidence,
                    event.snapshot_path,
                ),
            )
            event.id = int(cursor.lastrowid)

        logger.info("Инцидент #%d сохранён в БД (%s)", event.id, self.db_path)
        return event

    def list_incidents(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM incidents ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_summary(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            by_type_rows = conn.execute(
                "SELECT violation_type, COUNT(*) AS cnt FROM incidents GROUP BY violation_type"
            ).fetchall()
        return {
            "total_incidents": total,
            "by_violation_type": {row["violation_type"]: row["cnt"] for row in by_type_rows},
        }