"""SQLite persistence, per-user GPU-hour accounting, and idle GPU detection."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from gpu_k8s_copilot.config import IdlePolicy
from gpu_k8s_copilot.gpu_monitor.models import (
    HostPollResult,
    IdleGPUAlert,
    UserUsageRow,
)


POD_COLUMNS = ("pod_uid", "pod_namespace", "pod_name")
GroupBy = Literal["user", "namespace", "pod"]


def _owner_key(row: sqlite3.Row, group_by: GroupBy) -> str:
    """Billing owner of one process sample under the chosen grouping."""
    username = str(row["username"])
    if group_by == "user":
        return username
    if row["pod_namespace"]:
        if group_by == "namespace":
            return str(row["pod_namespace"])
        return f"{row['pod_namespace']}/{row['pod_name']}"
    if row["pod_uid"]:
        return f"pod-uid:{row['pod_uid']}"
    return f"host:{username}"  # not in Kubernetes: bill the Linux user


def _parse_utc_iso(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class MetricsStore:
    """SQLite-backed store for GPU telemetry samples and accounting queries."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._memory_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_conn = self._open_connection()
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def _get_conn(self) -> Iterator[sqlite3.Connection]:
        if self._memory_conn is not None:
            yield self._memory_conn
            return
        conn = self._open_connection()
        try:
            yield conn
        finally:
            conn.close()

    def close(self) -> None:
        """Close persistent in-memory SQLite connection if open."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def _init_schema(self) -> None:
        with self._get_conn() as conn:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS gpu_samples (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        host_name TEXT NOT NULL,
                        polled_at TEXT NOT NULL,
                        gpu_index INTEGER NOT NULL,
                        gpu_uuid TEXT NOT NULL,
                        gpu_name TEXT NOT NULL,
                        util_pct REAL NOT NULL,
                        mem_used_mb REAL NOT NULL,
                        mem_total_mb REAL NOT NULL,
                        temp_c REAL
                    );
                    CREATE INDEX IF NOT EXISTS idx_gpu_samples_lookup
                        ON gpu_samples (host_name, gpu_index, polled_at);
                    -- polled_at is stored as uniform UTC ISO-8601 text, so string
                    -- comparison orders it chronologically and can use this index.
                    CREATE INDEX IF NOT EXISTS idx_gpu_samples_time
                        ON gpu_samples (polled_at);

                    CREATE TABLE IF NOT EXISTS gpu_process_samples (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        sample_id INTEGER NOT NULL
                            REFERENCES gpu_samples(id) ON DELETE CASCADE,
                        pid INTEGER NOT NULL,
                        username TEXT NOT NULL,
                        mem_used_mb REAL NOT NULL,
                        elapsed_sec INTEGER NOT NULL,
                        command TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_gpu_proc_sample_id
                        ON gpu_process_samples (sample_id);
                    """
                )
                # Pod attribution columns, added in place so existing databases upgrade.
                existing = {
                    r["name"] for r in conn.execute("PRAGMA table_info(gpu_process_samples)")
                }
                for col in POD_COLUMNS:
                    if col not in existing:
                        conn.execute(f"ALTER TABLE gpu_process_samples ADD COLUMN {col} TEXT")

    def record_poll_results(self, results: list[HostPollResult]) -> int:
        """Persist GPU card and process samples from host poll results."""
        inserted = 0
        with self._get_conn() as conn:
            with conn:
                for result in results:
                    if result.error is not None:
                        continue
                    ts = _parse_utc_iso(result.polled_at.isoformat()).isoformat()
                    for card in result.cards:
                        cur = conn.execute(
                            """
                            INSERT INTO gpu_samples (
                                host_name, polled_at, gpu_index, gpu_uuid,
                                gpu_name, util_pct, mem_used_mb, mem_total_mb, temp_c
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                result.host_name,
                                ts,
                                card.index,
                                card.uuid,
                                card.name,
                                card.util_pct,
                                card.mem_used_mb,
                                card.mem_total_mb,
                                card.temp_c,
                            ),
                        )
                        sample_id = cur.lastrowid
                        inserted += 1
                        for proc in card.processes:
                            conn.execute(
                                """
                                INSERT INTO gpu_process_samples (
                                    sample_id, pid, username, mem_used_mb,
                                    elapsed_sec, command,
                                    pod_uid, pod_namespace, pod_name
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    sample_id,
                                    proc.pid,
                                    proc.username,
                                    proc.mem_used_mb,
                                    proc.elapsed_sec,
                                    proc.command,
                                    proc.pod_uid,
                                    proc.pod_namespace,
                                    proc.pod_name,
                                ),
                            )
        return inserted

    def prune(self, keep_days: float) -> int:
        """Delete samples older than keep_days (process rows cascade); return the count."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
        with self._get_conn() as conn:
            with conn:
                cur = conn.execute(
                    "DELETE FROM gpu_samples WHERE polled_at < ?", (cutoff.isoformat(),)
                )
        return cur.rowcount

    def latest_poll_by_host(self) -> dict[str, datetime]:
        """Return each host's newest sample time (failed polls record nothing)."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT host_name, MAX(polled_at) AS last FROM gpu_samples GROUP BY host_name"
            ).fetchall()
        return {str(r["host_name"]): _parse_utc_iso(str(r["last"])) for r in rows}

    def summarize_user_gpu_hours(
        self,
        hours: float = 24.0,
        default_interval_sec: int = 300,
        group_by: GroupBy = "user",
    ) -> list[UserUsageRow]:
        """Aggregate GPU-hours per user, namespace or pod over the lookback window."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        with self._get_conn() as conn:
            sample_rows = conn.execute(
                """
                SELECT id, host_name, gpu_index, polled_at, util_pct
                FROM gpu_samples
                WHERE polled_at >= ?
                ORDER BY host_name ASC, gpu_index ASC, polled_at ASC, id ASC
                """,
                (cutoff.isoformat(),),
            ).fetchall()
            proc_rows = conn.execute(
                """
                SELECT p.sample_id, p.username, p.mem_used_mb,
                       p.pod_uid, p.pod_namespace, p.pod_name
                FROM gpu_process_samples AS p
                JOIN gpu_samples AS s ON s.id = p.sample_id
                WHERE s.polled_at >= ?
                """,
                (cutoff.isoformat(),),
            ).fetchall()

        procs_by_sample: dict[int, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for row in proc_rows:
            procs_by_sample[int(row["sample_id"])][_owner_key(row, group_by)] += float(
                row["mem_used_mb"]
            )

        grouped: dict[tuple[str, int], list[tuple[int, datetime, float]]] = defaultdict(
            list
        )
        for row in sample_rows:
            ts = _parse_utc_iso(str(row["polled_at"]))
            if ts < cutoff:
                continue
            key = (str(row["host_name"]), int(row["gpu_index"]))
            grouped[key].append((int(row["id"]), ts, float(row["util_pct"])))

        user_hours: dict[str, float] = defaultdict(float)
        user_samples: dict[str, int] = defaultdict(int)
        user_util_sum: dict[str, float] = defaultdict(float)
        user_peak_mem: dict[str, float] = defaultdict(float)

        max_delta_sec = 2 * default_interval_sec
        for samples in grouped.values():
            deltas = [
                min(max(0.0, (cur[1] - prev[1]).total_seconds()), float(max_delta_sec))
                for prev, cur in zip(samples, samples[1:])
            ]
            # The first sample has no predecessor: assume the series' own cadence,
            # falling back to the default interval only for a single sample.
            deltas.insert(0, deltas[0] if deltas else float(default_interval_sec))
            for (sample_id, _ts, util_pct), delta_sec in zip(samples, deltas):

                owners_mem = procs_by_sample.get(sample_id)
                if not owners_mem:
                    continue
                # Split a shared card by each user's share of process memory; fall
                # back to an even split when memory is unknown (nvidia-smi [N/A] -> 0).
                total_mem = sum(owners_mem.values())
                for username, mem_mb in owners_mem.items():
                    share = mem_mb / total_mem if total_mem > 0 else 1.0 / len(owners_mem)
                    user_hours[username] += share * (delta_sec / 3600.0)
                    user_samples[username] += 1
                    user_util_sum[username] += util_pct
                    if mem_mb > user_peak_mem[username]:
                        user_peak_mem[username] = mem_mb

        rows = [
            UserUsageRow(
                username=username,
                gpu_hours=round(hours_val, 4),
                active_samples=user_samples[username],
                avg_util_pct=round(
                    user_util_sum[username] / user_samples[username], 2
                ),
                peak_mem_mb=round(user_peak_mem[username], 1),
            )
            for username, hours_val in user_hours.items()
        ]
        rows.sort(key=lambda r: (-r.gpu_hours, r.username))
        return rows

    def detect_idle_gpus(self, policy: IdlePolicy) -> list[IdleGPUAlert]:
        """Flag GPUs whose latest consecutive window stays at or below max_util_pct."""
        alerts: list[IdleGPUAlert] = []
        with self._get_conn() as conn:
            gpu_keys = conn.execute(
                """
                SELECT DISTINCT host_name, gpu_index
                FROM gpu_samples
                ORDER BY host_name ASC, gpu_index ASC
                """
            ).fetchall()
            newest_row = conn.execute("SELECT MAX(polled_at) FROM gpu_samples").fetchone()
            stale_before = (
                _parse_utc_iso(str(newest_row[0])) - timedelta(seconds=policy.stale_after_sec)
                if newest_row[0] is not None
                else None
            )

            for key in gpu_keys:
                host_name = str(key["host_name"])
                gpu_index = int(key["gpu_index"])
                recent = conn.execute(
                    """
                    SELECT id, polled_at, gpu_name, util_pct, mem_used_mb
                    FROM gpu_samples
                    WHERE host_name = ? AND gpu_index = ?
                    ORDER BY polled_at DESC, id DESC
                    LIMIT ?
                    """,
                    (host_name, gpu_index, policy.min_consecutive_samples),
                ).fetchall()

                if len(recent) < policy.min_consecutive_samples:
                    continue
                # A host that stopped reporting (removed, unreachable) must not keep
                # raising alerts from its last known samples.
                if stale_before is not None and _parse_utc_iso(
                    str(recent[0]["polled_at"])
                ) < stale_before:
                    continue
                if not all(
                    float(row["util_pct"]) <= policy.max_util_pct for row in recent
                ):
                    continue

                latest = recent[0]
                latest_id = int(latest["id"])
                proc_rows = conn.execute(
                    """
                    SELECT username
                    FROM gpu_process_samples
                    WHERE sample_id = ?
                    """,
                    (latest_id,),
                ).fetchall()
                owners = sorted({str(r["username"]) for r in proc_rows})
                has_processes = len(proc_rows) > 0
                latest_mem = float(latest["mem_used_mb"])
                category = (
                    "zombie_allocation"
                    if (latest_mem >= policy.zombie_mem_mb or has_processes)
                    else "unallocated_idle"
                )
                avg_util = sum(float(r["util_pct"]) for r in recent) / len(recent)
                alerts.append(
                    IdleGPUAlert(
                        host_name=host_name,
                        gpu_index=gpu_index,
                        gpu_name=str(latest["gpu_name"]),
                        consecutive_idle_samples=len(recent),
                        avg_util_pct=round(avg_util, 2),
                        mem_used_mb=round(latest_mem, 1),
                        category=category,
                        owners=owners,
                    )
                )
        return alerts
