"""
core/telemetry.py
Telemetría ligera en SQLite (modo WAL) para registrar ataques y sesiones de ClashFarmerbot.
Todas las escrituras son tolerantes a fallos: si ocurre un error de E/S o bloqueo,
se registra un warning y el flujo principal continúa sin interrupciones.
"""
from __future__ import annotations

import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Any, Iterator

from core.config import PROJECT_ROOT
from core.logger import get_logger

log = get_logger("telemetry")

DEFAULT_TELEMETRY_DB = os.path.join(PROJECT_ROOT, "logs", "telemetry.db")


class Telemetry:
    """Almacén SQLite en modo WAL para auditoría de ataques y sesiones."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or DEFAULT_TELEMETRY_DB
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=3.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=3000;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        try:
            if self.db_path != ":memory:":
                parent = os.path.dirname(os.path.abspath(self.db_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        start_ts REAL NOT NULL,
                        end_ts REAL,
                        stop_reason TEXT,
                        total_attacks INTEGER DEFAULT 0,
                        total_gold INTEGER DEFAULT 0,
                        total_elixir INTEGER DEFAULT 0,
                        total_dark INTEGER DEFAULT 0
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS attacks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id INTEGER,
                        ts REAL NOT NULL,
                        strategy TEXT,
                        loot_gold INTEGER DEFAULT 0,
                        loot_elixir INTEGER DEFAULT 0,
                        loot_dark INTEGER DEFAULT 0,
                        duration_s REAL DEFAULT 0.0,
                        destruction_pct REAL,
                        next_count INTEGER DEFAULT 0,
                        end_reason TEXT
                    )
                    """
                )
        except Exception as exc:
            log.warning("⚠️ No se pudo inicializar telemetría SQLite (%s): %s", self.db_path, exc)

    def get_journal_mode(self) -> str:
        """Retorna el journal_mode activo de la base de datos."""
        try:
            with self._connect() as conn:
                row = conn.execute("PRAGMA journal_mode;").fetchone()
                return str(row[0]).lower() if row else ""
        except Exception as exc:
            log.warning("⚠️ Error consultando journal_mode en telemetría: %s", exc)
            return ""

    def _run_with_schema_recovery(self, op):
        """Ejecuta `op()`; si falta la tabla tras borrado externo, reinicializa el esquema y reintenta 1 vez."""
        try:
            return op()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                log.warning("⚠️ Tabla ausente en telemetría (%s); reinicializando esquema y reintentando...", exc)
                self._init_db()
                return op()
            raise

    def start_session(self, start_ts: float | None = None) -> int | None:
        """Crea un registro de sesión y retorna su ID (o None si falla)."""
        ts_val = float(start_ts if start_ts is not None else time.time())

        def _op() -> int | None:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO sessions (start_ts, total_attacks, total_gold, total_elixir, total_dark)
                    VALUES (?, 0, 0, 0, 0)
                    """,
                    (ts_val,),
                )
                return int(cur.lastrowid) if cur.lastrowid is not None else None

        try:
            return self._run_with_schema_recovery(_op)
        except Exception as exc:
            log.warning("⚠️ Fallo registrando inicio de sesión en telemetría: %s", exc)
            return None

    def end_session(
        self,
        session_id: int | None,
        stop_reason: str | None = None,
        total_attacks: int = 0,
        total_gold: int = 0,
        total_elixir: int = 0,
        total_dark: int = 0,
        end_ts: float | None = None,
        start_ts: float | None = None,
    ) -> bool:
        """Cierra una sesión existente o inserta el resumen si no existía ID previo."""
        end_val = float(end_ts if end_ts is not None else time.time())

        def _op() -> bool:
            with self._connect() as conn:
                if session_id is not None:
                    cur = conn.execute(
                        """
                        UPDATE sessions
                           SET end_ts = ?,
                               stop_reason = ?,
                               total_attacks = ?,
                               total_gold = ?,
                               total_elixir = ?,
                               total_dark = ?
                         WHERE id = ?
                        """,
                        (
                            end_val,
                            stop_reason,
                            int(total_attacks),
                            int(total_gold),
                            int(total_elixir),
                            int(total_dark),
                            int(session_id),
                        ),
                    )
                    if cur.rowcount > 0:
                        return True
                conn.execute(
                    """
                    INSERT INTO sessions (
                        start_ts, end_ts, stop_reason,
                        total_attacks, total_gold, total_elixir, total_dark
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        float(start_ts if start_ts is not None else end_val),
                        end_val,
                        stop_reason,
                        int(total_attacks),
                        int(total_gold),
                        int(total_elixir),
                        int(total_dark),
                    ),
                )
            return True

        try:
            return bool(self._run_with_schema_recovery(_op))
        except Exception as exc:
            log.warning("⚠️ Fallo cerrando sesión en telemetría: %s", exc)
            return False

    def record_attack(
        self,
        strategy: str,
        loot_gold: int = 0,
        loot_elixir: int = 0,
        loot_dark: int = 0,
        duration_s: float = 0.0,
        destruction_pct: float | None = None,
        next_count: int = 0,
        end_reason: str = "completed",
        ts: float | None = None,
        session_id: int | None = None,
    ) -> bool:
        """Registra un ataque completado o abortado sin bloquear ni propagar excepciones."""
        ts_val = float(ts if ts is not None else time.time())
        pct_val = float(destruction_pct) if destruction_pct is not None else None

        def _op() -> bool:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO attacks (
                        session_id, ts, strategy,
                        loot_gold, loot_elixir, loot_dark,
                        duration_s, destruction_pct, next_count, end_reason
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(session_id) if session_id is not None else None,
                        ts_val,
                        str(strategy or "unknown"),
                        int(loot_gold or 0),
                        int(loot_elixir or 0),
                        int(loot_dark or 0),
                        round(float(duration_s or 0.0), 3),
                        pct_val,
                        int(next_count or 0),
                        str(end_reason or "unknown"),
                    ),
                )
            return True

        try:
            return bool(self._run_with_schema_recovery(_op))
        except Exception as exc:
            log.warning("⚠️ Fallo registrando ataque en telemetría (flujo continúa): %s", exc)
            return False

    def get_attacks(self, limit: int = 100) -> list[dict[str, Any]]:
        """Consulta los últimos ataques registrados (útil para reportes y pruebas)."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM attacks ORDER BY id DESC LIMIT ?", (int(limit),)
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as exc:
            log.warning("⚠️ Error leyendo ataques de telemetría: %s", exc)
            return []

    def get_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        """Consulta las últimas sesiones registradas (útil para reportes y pruebas)."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (int(limit),)
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception as exc:
            log.warning("⚠️ Error leyendo sesiones de telemetría: %s", exc)
            return []
