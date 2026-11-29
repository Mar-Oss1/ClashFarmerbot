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

    def __init__(self, db_path: str | None = None, read_only: bool = False):
        self.db_path = db_path or DEFAULT_TELEMETRY_DB
        self.read_only = bool(read_only)
        if not self.read_only:
            self._init_db()

    @contextmanager
    def _connect(self, read_only: bool | None = None) -> Iterator[sqlite3.Connection]:
        ro = self.read_only if read_only is None else bool(read_only)
        if ro and self.db_path != ":memory:":
            uri = f"file:{os.path.abspath(self.db_path)}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=3.0)
        else:
            conn = sqlite3.connect(self.db_path, timeout=3.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=3000;")
            yield conn
            if not ro:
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

    @staticmethod
    def _empty_summary(session_id: int | None = None) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "total_attacks": 0,
            "total_gold": 0,
            "total_elixir": 0,
            "total_dark": 0,
            "gold_per_hour": 0.0,
            "elixir_per_hour": 0.0,
            "dark_per_hour": 0.0,
            "avg_duration_s": 0.0,
            "avg_next_count": 0.0,
            "elapsed_hours": 0.0,
            "end_reasons": {},
            "stop_reason": None,
        }

    def _aggregate_attacks(
        self,
        conn: sqlite3.Connection,
        session_id: int | None = None,
        elapsed_hours: float | None = None,
        stop_reason: str | None = None,
    ) -> dict[str, Any]:
        where_sql = "WHERE session_id = ?" if session_id is not None else ""
        params: tuple[Any, ...] = (int(session_id),) if session_id is not None else ()

        row = conn.execute(
            f"""
            SELECT COUNT(*) AS cnt,
                   COALESCE(SUM(loot_gold), 0) AS sum_gold,
                   COALESCE(SUM(loot_elixir), 0) AS sum_elixir,
                   COALESCE(SUM(loot_dark), 0) AS sum_dark,
                   COALESCE(AVG(duration_s), 0.0) AS avg_dur,
                   COALESCE(AVG(next_count), 0.0) AS avg_next,
                   COALESCE(SUM(duration_s), 0.0) AS sum_dur,
                   MIN(ts) AS min_ts,
                   MAX(ts) AS max_ts
              FROM attacks
              {where_sql}
            """,
            params,
        ).fetchone()

        total_attacks = int(row["cnt"]) if row else 0
        if total_attacks == 0:
            empty = self._empty_summary(session_id=session_id)
            empty["stop_reason"] = stop_reason
            if elapsed_hours is not None:
                empty["elapsed_hours"] = round(max(0.0, float(elapsed_hours)), 4)
            return empty

        total_gold = int(row["sum_gold"])
        total_elixir = int(row["sum_elixir"])
        total_dark = int(row["sum_dark"])
        avg_dur = round(float(row["avg_dur"]), 2)
        avg_next = round(float(row["avg_next"]), 2)
        sum_dur = float(row["sum_dur"])

        eff_hours = float(elapsed_hours) if elapsed_hours is not None else 0.0
        if eff_hours <= 0.0:
            min_ts = row["min_ts"]
            max_ts = row["max_ts"]
            span_s = max(0.0, float(max_ts - min_ts)) if (min_ts is not None and max_ts is not None) else 0.0
            eff_hours = max(span_s, sum_dur, 1.0) / 3600.0

        reason_rows = conn.execute(
            f"""
            SELECT COALESCE(NULLIF(end_reason, ''), 'unknown') AS reason, COUNT(*) AS cnt
              FROM attacks
              {where_sql}
             GROUP BY reason
             ORDER BY cnt DESC, reason ASC
            """,
            params,
        ).fetchall()
        end_reasons = {str(r["reason"]): int(r["cnt"]) for r in reason_rows}

        return {
            "session_id": session_id,
            "total_attacks": total_attacks,
            "total_gold": total_gold,
            "total_elixir": total_elixir,
            "total_dark": total_dark,
            "gold_per_hour": round(total_gold / eff_hours, 1) if eff_hours > 0.0 else 0.0,
            "elixir_per_hour": round(total_elixir / eff_hours, 1) if eff_hours > 0.0 else 0.0,
            "dark_per_hour": round(total_dark / eff_hours, 1) if eff_hours > 0.0 else 0.0,
            "avg_duration_s": avg_dur,
            "avg_next_count": avg_next,
            "elapsed_hours": round(eff_hours, 4),
            "end_reasons": end_reasons,
            "stop_reason": stop_reason,
        }

    def get_session_summary(
        self,
        session_id: int | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Retorna métricas agregadas de la sesión indicada (o la más reciente) en solo lectura."""
        if self.db_path != ":memory:" and not os.path.exists(self.db_path):
            return self._empty_summary(session_id=session_id)
        try:
            with self._connect(read_only=True) as conn:
                if session_id is None:
                    s_row = conn.execute(
                        "SELECT * FROM sessions ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                else:
                    s_row = conn.execute(
                        "SELECT * FROM sessions WHERE id = ?", (int(session_id),)
                    ).fetchone()

                if s_row is None:
                    return self._empty_summary(session_id=session_id)

                sid = int(s_row["id"])
                cur_ts = float(now if now is not None else time.time())
                end_ts = float(s_row["end_ts"]) if s_row["end_ts"] is not None else cur_ts
                start_ts = float(s_row["start_ts"])
                elapsed_hours = max(0.0, end_ts - start_ts) / 3600.0
                return self._aggregate_attacks(
                    conn,
                    session_id=sid,
                    elapsed_hours=elapsed_hours if elapsed_hours > 0.0 else None,
                    stop_reason=s_row["stop_reason"],
                )
        except Exception as exc:
            log.debug("Lectura de resumen de sesión omitida (%s): %s", self.db_path, exc)
            return self._empty_summary(session_id=session_id)

    def get_historical_summary(self, now: float | None = None) -> dict[str, Any]:
        """Retorna métricas agregadas acumuladas de toda la base de datos en solo lectura."""
        if self.db_path != ":memory:" and not os.path.exists(self.db_path):
            return self._empty_summary()
        try:
            with self._connect(read_only=True) as conn:
                cur_ts = float(now if now is not None else time.time())
                s_row = conn.execute(
                    """
                    SELECT COALESCE(
                               SUM(
                                   CASE
                                       WHEN COALESCE(end_ts, ?) > start_ts
                                       THEN COALESCE(end_ts, ?) - start_ts
                                       ELSE 0.0
                                   END
                               ),
                               0.0
                           ) AS total_s
                      FROM sessions
                    """,
                    (cur_ts, cur_ts),
                ).fetchone()
                sess_hours = (float(s_row["total_s"]) / 3600.0) if s_row else 0.0
                return self._aggregate_attacks(
                    conn,
                    session_id=None,
                    elapsed_hours=sess_hours if sess_hours > 0.0 else None,
                )
        except Exception as exc:
            log.debug("Lectura de resumen histórico omitida (%s): %s", self.db_path, exc)
            return self._empty_summary()

    def get_dashboard_metrics(
        self,
        session_id: int | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Obtiene en una sola lectura el resumen de sesión actual y el acumulado histórico."""
        return {
            "session": self.get_session_summary(session_id=session_id, now=now),
            "historical": self.get_historical_summary(now=now),
        }
