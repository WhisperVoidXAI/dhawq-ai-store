"""SQLite store: customers, the event log (simulated history + live clicks) and orders."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY, name TEXT, city TEXT, gender TEXT, persona TEXT, persona_ar TEXT,
  budget REAL, live INTEGER DEFAULT 0, created INTEGER
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, product_id INTEGER, type TEXT, ts INTEGER,
  source TEXT DEFAULT 'sim'
);
CREATE INDEX IF NOT EXISTS ev_user ON events(user_id, ts);
CREATE INDEX IF NOT EXISTS ev_ts ON events(ts);
CREATE TABLE IF NOT EXISTS orders (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, items TEXT, total REAL, ts INTEGER,
  rec_items INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(SCHEMA)

    def q(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql: str, args=()):
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def x(self, sql: str, args=()) -> int:
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur.lastrowid

    # ---- meta
    def get_meta(self, key: str, default=None):
        r = self.one("SELECT value FROM meta WHERE key=?", (key,))
        return json.loads(r["value"]) if r else default

    def set_meta(self, key: str, value) -> None:
        self.x("INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
               (key, json.dumps(value, ensure_ascii=False)))

    # ---- seeding
    def is_seeded(self) -> bool:
        return bool(self.get_meta("seeded"))

    def seed(self, users: list[dict], events: list[tuple]) -> None:
        with self.lock:
            self.conn.executemany(
                "INSERT INTO users(id, name, city, gender, persona, persona_ar, budget, live, created) "
                "VALUES(:id, :name, :city, :gender, :persona, :persona_ar, :budget, 0, 0)", users)
            self.conn.executemany("INSERT INTO events(user_id, product_id, type, ts, source) VALUES(?, ?, ?, ?, 'sim')",
                                  events)
            self.conn.commit()
        self.set_meta("seeded", True)

    # ---- users and events
    def user(self, uid: int):
        return self.one("SELECT * FROM users WHERE id=?", (uid,))

    def new_visitor(self) -> dict:
        uid = max(100000, (self.one("SELECT MAX(id) m FROM users")["m"] or 0) + 1)
        self.x("INSERT INTO users(id, name, city, gender, persona, persona_ar, budget, live, created) "
               "VALUES(?, 'زائر جديد', '', '', 'visitor', 'زائر جديد', 0, 1, ?)", (uid, int(time.time())))
        return self.user(uid)

    def add_event(self, uid: int, pid: int, typ: str, ts: int | None = None) -> None:
        self.x("INSERT INTO events(user_id, product_id, type, ts, source) VALUES(?, ?, ?, ?, 'live')",
               (uid, pid, typ, ts or int(time.time())))

    def user_events(self, uid: int) -> list[tuple]:
        return [(r["user_id"], r["product_id"], r["type"], r["ts"])
                for r in self.q("SELECT user_id, product_id, type, ts FROM events WHERE user_id=? ORDER BY ts", (uid,))]

    def all_events(self) -> list[tuple]:
        with self.lock:
            return [tuple(r) for r in self.conn.execute("SELECT user_id, product_id, type, ts FROM events ORDER BY ts")]

    def live_events(self, limit: int = 30) -> list[dict]:
        return self.q("SELECT e.*, u.name FROM events e LEFT JOIN users u ON u.id = e.user_id "
                      "WHERE e.source='live' ORDER BY e.id DESC LIMIT ?", (limit,))

    def add_order(self, uid: int, items: list[dict], total: float, rec_items: int) -> int:
        return self.x("INSERT INTO orders(user_id, items, total, ts, rec_items) VALUES(?, ?, ?, ?, ?)",
                      (uid, json.dumps(items, ensure_ascii=False), total, int(time.time()), rec_items))
