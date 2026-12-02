"""SQLite run state: which step of which short is done, failed or waiting, plus the cost log."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shorts (
    id TEXT PRIMARY KEY, episode_id TEXT NOT NULL REFERENCES episodes(id),
    beat INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    scope TEXT NOT NULL, step TEXT NOT NULL, status TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL,
    PRIMARY KEY (scope, step)
);
CREATE TABLE IF NOT EXISTS shots (
    short_id TEXT NOT NULL, shot_id TEXT NOT NULL, status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL,
    PRIMARY KEY (short_id, shot_id)
);
CREATE TABLE IF NOT EXISTS approvals (
    short_id TEXT NOT NULL, gate INTEGER NOT NULL, status TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL,
    PRIMARY KEY (short_id, gate)
);
CREATE TABLE IF NOT EXISTS costs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
    episode_id TEXT NOT NULL, short_id TEXT, step TEXT NOT NULL,
    provider TEXT NOT NULL, model TEXT NOT NULL,
    units REAL NOT NULL, unit TEXT NOT NULL, cost_usd REAL NOT NULL,
    cached INTEGER NOT NULL DEFAULT 0
);
"""

# Step status values.
DONE, FAILED, RUNNING, WAITING = "done", "failed", "running", "waiting"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Scope:
    """Who a cost belongs to. Episode-level work has no short."""

    episode_id: str
    short_id: str | None = None

    @property
    def key(self) -> str:
        return self.short_id or self.episode_id


class BudgetExceeded(RuntimeError):
    pass


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._local = threading.local()
        self.conn.executescript(SCHEMA)

    @property
    def conn(self) -> sqlite3.Connection:
        """One connection per thread: the web UI reads while a background run writes."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn = conn
        return conn

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self.conn:
            return self.conn.execute(sql, args)

    # --- episodes and shorts ---

    def add_episode(self, episode_id: str, source: str) -> None:
        self._exec(
            "INSERT OR IGNORE INTO episodes (id, source, created_at) VALUES (?, ?, ?)",
            (episode_id, source, now()),
        )

    def episode(self, episode_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()

    def find_episode_by_source(self, source: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM episodes WHERE source = ?", (source,)).fetchone()

    def add_short(self, episode_id: str, beat: int) -> str:
        n = self.conn.execute(
            "SELECT COUNT(*) FROM shorts WHERE episode_id = ?", (episode_id,)
        ).fetchone()[0]
        short_id = f"{episode_id}-{n + 1:02d}"
        self._exec(
            "INSERT INTO shorts (id, episode_id, beat, created_at) VALUES (?, ?, ?, ?)",
            (short_id, episode_id, beat, now()),
        )
        return short_id

    def short(self, short_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM shorts WHERE id = ?", (short_id,)).fetchone()

    def episodes(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM episodes ORDER BY created_at, id").fetchall()

    def shorts(self, episode_id: str | None = None) -> list[sqlite3.Row]:
        if episode_id:
            sql, args = "SELECT * FROM shorts WHERE episode_id = ? ORDER BY id", (episode_id,)
        else:
            sql, args = "SELECT * FROM shorts ORDER BY created_at, id", ()
        return self.conn.execute(sql, args).fetchall()

    # --- steps ---

    def set_step(self, scope: str, step: str, status: str, detail: str = "") -> None:
        self._exec(
            "INSERT INTO steps (scope, step, status, detail, updated_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (scope, step) DO UPDATE SET status = excluded.status, "
            "detail = excluded.detail, updated_at = excluded.updated_at",
            (scope, step, status, detail, now()),
        )

    def step(self, scope: str, step: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM steps WHERE scope = ? AND step = ?", (scope, step)
        ).fetchone()

    def step_status(self, scope: str, step: str) -> str | None:
        row = self.step(scope, step)
        return row["status"] if row else None

    def steps(self, scope: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM steps WHERE scope = ? ORDER BY updated_at, rowid", (scope,)
        ).fetchall()

    def reset_steps(self, scope: str, steps: list[str]) -> None:
        for step in steps:
            self._exec("DELETE FROM steps WHERE scope = ? AND step = ?", (scope, step))

    # --- shots ---

    def set_shot(self, short_id: str, shot_id: str, status: str, attempts: int) -> None:
        self._exec(
            "INSERT INTO shots (short_id, shot_id, status, attempts, updated_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (short_id, shot_id) DO UPDATE SET "
            "status = excluded.status, attempts = excluded.attempts, "
            "updated_at = excluded.updated_at",
            (short_id, shot_id, status, attempts, now()),
        )

    def shot_rows(self, short_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM shots WHERE short_id = ? ORDER BY shot_id", (short_id,)
        ).fetchall()

    # --- approvals ---

    def set_approval(self, short_id: str, gate: int, status: str, note: str = "") -> None:
        self._exec(
            "INSERT INTO approvals (short_id, gate, status, note, updated_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (short_id, gate) DO UPDATE SET "
            "status = excluded.status, note = excluded.note, updated_at = excluded.updated_at",
            (short_id, gate, status, note, now()),
        )

    def approval(self, short_id: str, gate: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM approvals WHERE short_id = ? AND gate = ?", (short_id, gate)
        ).fetchone()

    def approval_status(self, short_id: str, gate: int) -> str | None:
        row = self.approval(short_id, gate)
        return row["status"] if row else None

    def pending_approvals(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM approvals WHERE status = 'pending' ORDER BY updated_at"
        ).fetchall()

    # --- costs ---

    def record_cost(
        self,
        scope: Scope,
        step: str,
        provider: str,
        model: str,
        units: float,
        unit: str,
        cost_usd: float,
        cached: bool = False,
    ) -> None:
        self._exec(
            "INSERT INTO costs (ts, episode_id, short_id, step, provider, model, units, unit, "
            "cost_usd, cached) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now(), scope.episode_id, scope.short_id, step, provider, model, units, unit,
             cost_usd, int(cached)),
        )

    def spent(self, short_id: str) -> float:
        return self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) FROM costs WHERE short_id = ?", (short_id,)
        ).fetchone()[0]

    def episode_spent(self, episode_id: str) -> float:
        return self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) FROM costs "
            "WHERE episode_id = ? AND short_id IS NULL", (episode_id,)
        ).fetchone()[0]

    def costs(self, short_id: str | None = None) -> list[sqlite3.Row]:
        if short_id:
            sql, args = "SELECT * FROM costs WHERE short_id = ? ORDER BY id", (short_id,)
        else:
            sql, args = "SELECT * FROM costs ORDER BY id", ()
        return self.conn.execute(sql, args).fetchall()

    def check_budget(self, scope: Scope, estimate: float, cap: float) -> None:
        """Stop before a paid call that would take a short past its spending cap."""
        if scope.short_id is None:
            return
        spent = self.spent(scope.short_id)
        if spent + estimate > cap:
            raise BudgetExceeded(
                f"Spending cap reached for {scope.short_id}: ${spent:.2f} spent, next call is "
                f"about ${estimate:.2f}, cap is ${cap:.2f}. Raise spending_cap_per_short to go on."
            )
