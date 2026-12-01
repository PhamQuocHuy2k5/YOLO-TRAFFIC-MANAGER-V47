from __future__ import annotations

from typing import Any

import pyodbc

from .config import get_sql_settings


class DatabaseManager:
    def __init__(self) -> None:
        self.conn: pyodbc.Connection | None = None
        self.driver: str | None = None

    @staticmethod
    def _choose_driver() -> str:
        drivers = list(pyodbc.drivers())
        preferred = [
            "SQL Server Native Client 11.0",
            "SQL Server",
            "ODBC Driver 17 for SQL Server",
            "ODBC Driver 18 for SQL Server",
        ]
        for name in preferred:
            if name in drivers:
                return name
        raise RuntimeError(
            "Không tìm thấy ODBC Driver cho SQL Server. "
            "Hãy cài Microsoft ODBC Driver 18 for SQL Server rồi chạy lại."
        )

    @classmethod
    def build_connection_string(cls, database_override: str | None = None) -> tuple[str, str]:
        settings = get_sql_settings()
        driver = cls._choose_driver()
        database = database_override or settings["database"]

        parts = [
            f"DRIVER={{{driver}}}",
            f"SERVER={settings['server']}",
            f"DATABASE={database}",
            "Encrypt=no",
            "TrustServerCertificate=yes",
            "Connection Timeout=5",
        ]

        if settings["trusted_connection"]:
            parts.append("Trusted_Connection=yes")
        else:
            if not settings["username"]:
                raise RuntimeError("SQL Authentication đang bật nhưng username đang để trống.")
            parts.extend([
                f"UID={settings['username']}",
                f"PWD={settings['password']}",
            ])

        return ";".join(parts) + ";", driver

    def connect(self) -> pyodbc.Connection:
        if self.conn is not None:
            try:
                self.conn.cursor().execute("SELECT 1")
                return self.conn
            except pyodbc.Error:
                self.close()

        conn_str, self.driver = self.build_connection_string()
        self.conn = pyodbc.connect(conn_str, autocommit=False)
        return self.conn

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            finally:
                self.conn = None

    def test_connection(self) -> tuple[bool, str]:
        try:
            conn = self.connect()
            cur = conn.cursor()
            row = cur.execute(
                "SELECT @@SERVERNAME AS server_name, DB_NAME() AS database_name"
            ).fetchone()
            cur.close()
            return True, f"SQL Server: {row.server_name} | Database: {row.database_name} | Driver: {self.driver}"
        except Exception as exc:
            self.close()
            return False, str(exc)

    def ensure_tables(self) -> None:
        conn = self.connect()
        cur = conn.cursor()
        cur.execute(
            """
            IF OBJECT_ID(N'dbo.detections', N'U') IS NULL
            BEGIN
                CREATE TABLE dbo.detections (
                    id INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
                    source_name NVARCHAR(255) NOT NULL,
                    source_type NVARCHAR(20) NOT NULL,
                    output_path NVARCHAR(1000) NULL,
                    created_at DATETIME2 NOT NULL CONSTRAINT DF_detections_created_at DEFAULT SYSDATETIME()
                );
            END;

            IF OBJECT_ID(N'dbo.detection_details', N'U') IS NULL
            BEGIN
                CREATE TABLE dbo.detection_details (
                    id INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
                    detection_id INT NOT NULL,
                    class_name NVARCHAR(100) NOT NULL,
                    quantity INT NOT NULL CONSTRAINT DF_detection_details_quantity DEFAULT 0,
                    avg_confidence DECIMAL(7,6) NOT NULL CONSTRAINT DF_detection_details_conf DEFAULT 0,
                    CONSTRAINT FK_detection_details_detections
                        FOREIGN KEY (detection_id) REFERENCES dbo.detections(id) ON DELETE CASCADE
                );
            END;
            """
        )
        cur.execute(
            """
            IF OBJECT_ID('dbo.traffic_events', 'U') IS NULL
            BEGIN
                CREATE TABLE dbo.traffic_events (
                    id INT IDENTITY(1,1) PRIMARY KEY,
                    detection_id INT NOT NULL,
                    track_id INT NULL,
                    class_name NVARCHAR(50) NOT NULL,
                    direction NVARCHAR(20) NULL,
                    frame_index INT NULL,
                    confidence DECIMAL(7,6) NOT NULL CONSTRAINT DF_traffic_events_conf DEFAULT 0,
                    created_at DATETIME2 NOT NULL CONSTRAINT DF_traffic_events_created DEFAULT SYSDATETIME(),
                    CONSTRAINT FK_traffic_events_detections
                        FOREIGN KEY (detection_id) REFERENCES dbo.detections(id) ON DELETE CASCADE
                );
            END;
            """
        )
        cur.execute(
            """
            IF OBJECT_ID('dbo.license_plate_events', 'U') IS NULL
            BEGIN
                CREATE TABLE dbo.license_plate_events (
                    id INT IDENTITY(1,1) PRIMARY KEY,
                    detection_id INT NOT NULL,
                    track_id INT NULL,
                    vehicle_type NVARCHAR(50) NULL,
                    plate_text NVARCHAR(30) NOT NULL,
                    plate_color NVARCHAR(30) NULL,
                    plate_category NVARCHAR(200) NULL,
                    plate_confidence DECIMAL(7,6) NOT NULL CONSTRAINT DF_plate_events_det_conf DEFAULT 0,
                    ocr_confidence DECIMAL(7,6) NOT NULL CONSTRAINT DF_plate_events_ocr_conf DEFAULT 0,
                    created_at DATETIME2 NOT NULL CONSTRAINT DF_plate_events_created DEFAULT SYSDATETIME(),
                    CONSTRAINT FK_plate_events_detections
                        FOREIGN KEY (detection_id) REFERENCES dbo.detections(id) ON DELETE CASCADE
                );
            END;
            """
        )
        cur.execute(
            """
            IF OBJECT_ID(N'dbo.violation_review_events', N'U') IS NULL
            BEGIN
                CREATE TABLE dbo.violation_review_events (
                    id INT IDENTITY(1,1) PRIMARY KEY,
                    detection_id INT NOT NULL,
                    event_type NVARCHAR(100) NOT NULL,
                    track_id INT NULL,
                    frame_index INT NULL,
                    label NVARCHAR(300) NULL,
                    status NVARCHAR(50) NOT NULL DEFAULT N'can_xac_minh',
                    evidence_image NVARCHAR(1000) NULL,
                    riders_observed INT NULL,
                    confidence FLOAT NULL,
                    method NVARCHAR(300) NULL,
                    created_at DATETIME2 NOT NULL DEFAULT SYSDATETIME(),
                    CONSTRAINT FK_review_events_detection
                        FOREIGN KEY (detection_id) REFERENCES dbo.detections(id) ON DELETE CASCADE
                );
            END;
            """
        )
        conn.commit()
        cur.close()

    def save_detection(
        self,
        source_name: str,
        source_type: str,
        output_path: str,
        summary: dict[str, dict[str, float | int]],
        events: list[dict[str, Any]] | None = None,
        plates: list[dict[str, Any]] | None = None,
        suspected_events: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, str]:
        try:
            self.ensure_tables()
            conn = self.connect()
            cur = conn.cursor()
            row = cur.execute(
                """
                INSERT INTO dbo.detections(source_name, source_type, output_path)
                OUTPUT INSERTED.id
                VALUES (?, ?, ?)
                """,
                source_name,
                source_type,
                output_path,
            ).fetchone()
            detection_id = int(row[0])

            for class_name, data in summary.items():
                cur.execute(
                    """
                    INSERT INTO dbo.detection_details(
                        detection_id, class_name, quantity, avg_confidence
                    ) VALUES (?, ?, ?, ?)
                    """,
                    detection_id,
                    class_name,
                    int(data.get("count", 0)),
                    float(data.get("avg_conf", 0.0)),
                )

            for event in events or []:
                cur.execute(
                    """
                    INSERT INTO dbo.traffic_events(
                        detection_id, track_id, class_name, direction, frame_index, confidence
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    detection_id,
                    event.get("track_id"),
                    str(event.get("class_name", "")),
                    str(event.get("direction", "")),
                    event.get("frame_index"),
                    float(event.get("confidence", 0.0)),
                )

            for plate in plates or []:
                plate_text = str(plate.get("plate_text", "")).strip()
                if not plate_text:
                    continue
                cur.execute(
                    """
                    INSERT INTO dbo.license_plate_events(
                        detection_id, track_id, vehicle_type, plate_text, plate_color,
                        plate_category, plate_confidence, ocr_confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    detection_id,
                    plate.get("track_id"),
                    str(plate.get("vehicle_type", "")),
                    plate_text,
                    str(plate.get("plate_color", "")),
                    str(plate.get("plate_category", "")),
                    float(plate.get("plate_confidence", 0.0)),
                    float(plate.get("ocr_confidence", 0.0)),
                )

            # Store review-only evidence in the same transaction as detection.
            # Parameterized statements avoid SQL injection from model labels.
            for event in suspected_events or []:
                cur.execute(
                    """INSERT INTO dbo.violation_review_events (
                        detection_id, event_type, track_id, frame_index, label,
                        status, evidence_image, riders_observed, confidence, method
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    detection_id,
                    str(event.get('type', 'unknown'))[:100],
                    event.get('track_id'), event.get('frame_index'),
                    str(event.get('label', ''))[:300],
                    'can_xac_minh',
                    str(event.get('evidence_image') or '')[:1000] or None,
                    event.get('riders_observed'),
                    event.get('confidence'),
                    str(event.get('method', ''))[:300],
                )

            conn.commit()
            cur.close()
            event_note = f" | {len(events or [])} sự kiện qua vạch" if events else ""
            plate_note = f" | {len(plates or [])} biển số" if plates else ""
            review_note = f" | {len(suspected_events or [])} nghi vấn" if suspected_events else ""
            return True, f"Đã lưu vào SQL Server (ID #{detection_id}){event_note}{plate_note}{review_note}."
        except Exception as exc:
            try:
                if self.conn is not None:
                    self.conn.rollback()
            except Exception:
                pass
            return False, f"Không lưu được SQL Server: {exc}"

    def get_history(self, limit: int = 200) -> list[dict[str, Any]]:
        try:
            self.ensure_tables()
            conn = self.connect()
            safe_limit = max(1, min(int(limit), 1000))
            cur = conn.cursor()
            rows = cur.execute(
                f"""
                SELECT TOP {safe_limit}
                    d.id,
                    d.source_name,
                    d.source_type,
                    d.output_path,
                    d.created_at,
                    COALESCE(SUM(dd.quantity), 0) AS total_objects
                FROM dbo.detections AS d
                LEFT JOIN dbo.detection_details AS dd ON dd.detection_id = d.id
                GROUP BY d.id, d.source_name, d.source_type, d.output_path, d.created_at
                ORDER BY d.id DESC
                """
            ).fetchall()
            result = [
                {
                    "id": int(r.id),
                    "source_name": r.source_name,
                    "source_type": r.source_type,
                    "output_path": r.output_path,
                    "created_at": r.created_at,
                    "total_objects": int(r.total_objects or 0),
                }
                for r in rows
            ]
            cur.close()
            return result
        except Exception:
            return []

    def get_detail(self, detection_id: int) -> list[dict[str, Any]]:
        try:
            conn = self.connect()
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT class_name, quantity, avg_confidence
                FROM dbo.detection_details
                WHERE detection_id = ?
                ORDER BY quantity DESC, class_name ASC
                """,
                int(detection_id),
            ).fetchall()
            result = [
                {
                    "class_name": r.class_name,
                    "quantity": int(r.quantity),
                    "avg_confidence": float(r.avg_confidence),
                }
                for r in rows
            ]
            cur.close()
            return result
        except Exception:
            return []

    def get_events(self, detection_id: int) -> list[dict[str, Any]]:
        try:
            conn = self.connect()
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT track_id, class_name, direction, frame_index, confidence, created_at
                FROM dbo.traffic_events
                WHERE detection_id = ?
                ORDER BY frame_index ASC, id ASC
                """,
                int(detection_id),
            ).fetchall()
            result = [
                {
                    "track_id": int(r.track_id) if r.track_id is not None else None,
                    "class_name": r.class_name,
                    "direction": r.direction,
                    "frame_index": int(r.frame_index) if r.frame_index is not None else None,
                    "confidence": float(r.confidence),
                    "created_at": r.created_at,
                }
                for r in rows
            ]
            cur.close()
            return result
        except Exception:
            return []

    def get_recent_plates(self, limit: int = 5) -> list[dict[str, Any]]:
        """Recent actual OCR events; never manufacture plates or confidence values.

        Query events directly (not sessions), so recent-recognition cards display
        the actual plate, vehicle type and OCR confidence. The output_path is a
        full-frame result image when present; it must not be described as a crop.
        """
        try:
            self.ensure_tables()
            conn = self.connect()
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT TOP (?) p.plate_text, p.vehicle_type, p.ocr_confidence,
                    p.created_at, d.output_path, d.id AS detection_id
                FROM dbo.license_plate_events AS p
                JOIN dbo.detections AS d ON d.id = p.detection_id
                WHERE LTRIM(RTRIM(p.plate_text)) <> ''
                ORDER BY p.created_at DESC, p.id DESC
                """, max(1, min(int(limit), 30))
            ).fetchall()
            cur.close()
            return [{
                "plate_text": str(r.plate_text),
                "vehicle_type": str(r.vehicle_type or "Chưa rõ"),
                "ocr_confidence": float(r.ocr_confidence or 0),
                "created_at": r.created_at,
                "output_path": str(r.output_path or ""),
                "detection_id": int(r.detection_id),
            } for r in rows]
        except Exception:
            return []

    def get_plates(self, detection_id: int) -> list[dict[str, Any]]:
        try:
            self.ensure_tables()
            conn = self.connect()
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT track_id, vehicle_type, plate_text, plate_color, plate_category,
                       plate_confidence, ocr_confidence, created_at
                FROM dbo.license_plate_events
                WHERE detection_id = ?
                ORDER BY id ASC
                """,
                int(detection_id),
            ).fetchall()
            result = [
                {
                    "track_id": int(r.track_id) if r.track_id is not None else None,
                    "vehicle_type": r.vehicle_type,
                    "plate_text": r.plate_text,
                    "plate_color": r.plate_color,
                    "plate_category": r.plate_category,
                    "plate_confidence": float(r.plate_confidence),
                    "ocr_confidence": float(r.ocr_confidence),
                    "created_at": r.created_at,
                }
                for r in rows
            ]
            cur.close()
            return result
        except Exception:
            return []

    def get_report_bundle(self, start_dt, end_dt) -> dict[str, list[dict[str, Any]]]:
        """Lấy toàn bộ dữ liệu báo cáo trong khoảng [start_dt, end_dt)."""
        self.ensure_tables()
        conn = self.connect()
        cur = conn.cursor()

        sessions_rows = cur.execute(
            """
            SELECT d.id, d.source_name, d.source_type, d.output_path, d.created_at,
                   COALESCE(SUM(dd.quantity), 0) AS total_objects
            FROM dbo.detections d
            LEFT JOIN dbo.detection_details dd ON dd.detection_id = d.id
            WHERE d.created_at >= ? AND d.created_at < ?
            GROUP BY d.id, d.source_name, d.source_type, d.output_path, d.created_at
            ORDER BY d.created_at ASC, d.id ASC
            """, start_dt, end_dt
        ).fetchall()
        sessions = [{
            "id": int(r.id), "source_name": r.source_name, "source_type": r.source_type,
            "output_path": r.output_path, "created_at": r.created_at,
            "total_objects": int(r.total_objects or 0),
        } for r in sessions_rows]

        detail_rows = cur.execute(
            """
            SELECT dd.detection_id, d.source_name, dd.class_name, dd.quantity,
                   dd.avg_confidence, d.created_at
            FROM dbo.detection_details dd
            JOIN dbo.detections d ON d.id = dd.detection_id
            WHERE d.created_at >= ? AND d.created_at < ?
            ORDER BY d.created_at ASC, dd.detection_id ASC, dd.quantity DESC
            """, start_dt, end_dt
        ).fetchall()
        details = [{
            "detection_id": int(r.detection_id), "source_name": r.source_name,
            "class_name": r.class_name, "quantity": int(r.quantity or 0),
            "avg_confidence": float(r.avg_confidence or 0), "created_at": r.created_at,
        } for r in detail_rows]

        event_rows = cur.execute(
            """
            SELECT e.detection_id, d.source_name, e.track_id, e.class_name, e.direction,
                   e.frame_index, e.confidence, e.created_at
            FROM dbo.traffic_events e
            JOIN dbo.detections d ON d.id = e.detection_id
            WHERE d.created_at >= ? AND d.created_at < ?
            ORDER BY e.created_at ASC, e.id ASC
            """, start_dt, end_dt
        ).fetchall()
        events = [{
            "detection_id": int(r.detection_id), "source_name": r.source_name,
            "track_id": int(r.track_id) if r.track_id is not None else None,
            "class_name": r.class_name, "direction": r.direction,
            "frame_index": int(r.frame_index) if r.frame_index is not None else None,
            "confidence": float(r.confidence or 0), "created_at": r.created_at,
        } for r in event_rows]

        plate_rows = cur.execute(
            """
            SELECT p.detection_id, d.source_name, p.track_id, p.vehicle_type, p.plate_text,
                   p.plate_color, p.plate_category, p.plate_confidence, p.ocr_confidence,
                   p.created_at
            FROM dbo.license_plate_events p
            JOIN dbo.detections d ON d.id = p.detection_id
            WHERE d.created_at >= ? AND d.created_at < ?
            ORDER BY p.created_at ASC, p.id ASC
            """, start_dt, end_dt
        ).fetchall()
        plates = [{
            "detection_id": int(r.detection_id), "source_name": r.source_name,
            "track_id": int(r.track_id) if r.track_id is not None else None,
            "vehicle_type": r.vehicle_type, "plate_text": r.plate_text,
            "plate_color": r.plate_color, "plate_category": r.plate_category,
            "plate_confidence": float(r.plate_confidence or 0),
            "ocr_confidence": float(r.ocr_confidence or 0), "created_at": r.created_at,
        } for r in plate_rows]
        cur.close()
        return {"sessions": sessions, "details": details, "events": events, "plates": plates}

    def delete_detection(self, detection_id: int) -> tuple[bool, str]:
        try:
            conn = self.connect()
            cur = conn.cursor()
            cur.execute("DELETE FROM dbo.detections WHERE id = ?", int(detection_id))
            conn.commit()
            count = cur.rowcount
            cur.close()
            if count:
                return True, "Đã xóa bản ghi."
            return False, "Không tìm thấy bản ghi."
        except Exception as exc:
            try:
                if self.conn is not None:
                    self.conn.rollback()
            except Exception:
                pass
            return False, str(exc)


    def clear_history(self) -> tuple[bool, str]:
        """Xóa toàn bộ lịch sử nhận diện và chi tiết liên quan."""
        try:
            self.ensure_tables()
            conn = self.connect()
            cur = conn.cursor()
            cur.execute("DELETE FROM dbo.detections")
            conn.commit()
            cur.close()
            return True, "Đã xóa toàn bộ lịch sử nhận diện."
        except Exception as exc:
            try:
                if self.conn is not None:
                    self.conn.rollback()
            except Exception:
                pass
            return False, str(exc)

    def get_statistics(self) -> list[dict[str, Any]]:
        try:
            self.ensure_tables()
            conn = self.connect()
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT
                    class_name,
                    SUM(quantity) AS total_quantity,
                    CAST(AVG(CAST(avg_confidence AS FLOAT)) AS DECIMAL(7,4)) AS avg_confidence
                FROM dbo.detection_details
                GROUP BY class_name
                ORDER BY total_quantity DESC, class_name ASC
                """
            ).fetchall()
            result = [
                {
                    "class_name": r.class_name,
                    "total_quantity": int(r.total_quantity or 0),
                    "avg_confidence": float(r.avg_confidence or 0),
                }
                for r in rows
            ]
            cur.close()
            return result
        except Exception:
            return []
