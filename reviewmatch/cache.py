"""Evidence cache: one row per (review, exact characteristic wording, model, prompt version).

Changing a weight never needs the model again; only new wording does. Every call opens
its own short-lived connection, so the file can be replaced (e.g. restored from the
Hugging Face backup) without leaving a stale, read-only handle behind."""

import sqlite3
import threading
import time
from contextlib import closing

from .score import Evidence

SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence (
    review_id TEXT, char_key TEXT, model TEXT, prompt_version TEXT,
    presence TEXT, attitude TEXT, quote TEXT, quote_ok INTEGER,
    created_at TEXT,
    PRIMARY KEY (review_id, char_key, model, prompt_version));
CREATE TABLE IF NOT EXISTS spend (day TEXT PRIMARY KEY, usd REAL);
"""


class EvidenceCache:
    def __init__(self, path, model, prompt_version):
        self.path, self.model, self.prompt_version = path, model, prompt_version
        self._lock = threading.Lock()
        with self._lock, closing(self._connect()) as con:
            con.executescript(SCHEMA)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def get(self, review_ids, char_keys):
        review_ids, char_keys = list(review_ids), list(char_keys)
        if not review_ids or not char_keys:
            return {}
        out = {}
        with self._lock, closing(self._connect()) as con:
            for i in range(0, len(review_ids), 400):
                chunk = review_ids[i:i + 400]
                q = (f"SELECT review_id, char_key, presence, attitude, quote, quote_ok FROM evidence "
                     f"WHERE model = ? AND prompt_version = ? "
                     f"AND review_id IN ({','.join('?' * len(chunk))}) "
                     f"AND char_key IN ({','.join('?' * len(char_keys))})")
                for rid, key, pres, att, quote, ok in con.execute(
                        q, [self.model, self.prompt_version, *chunk, *char_keys]):
                    out[(rid, key)] = Evidence(rid, key, pres, att, quote, bool(ok))
        return out

    def put(self, evidence):
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        rows = [(e.review_id, e.char_key, self.model, self.prompt_version, e.presence,
                 e.attitude, e.quote, int(e.quote_ok), now) for e in evidence]
        with self._lock, closing(self._connect()) as con:
            con.executemany("INSERT OR REPLACE INTO evidence VALUES (?,?,?,?,?,?,?,?,?)", rows)
            con.commit()

    def add_spend(self, usd):
        day = time.strftime("%Y-%m-%d")
        with self._lock, closing(self._connect()) as con:
            con.execute(
                "INSERT INTO spend VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET usd = usd + ?",
                (day, usd, usd))
            con.commit()

    def spent_today(self):
        with self._lock, closing(self._connect()) as con:
            row = con.execute("SELECT usd FROM spend WHERE day = ?",
                              (time.strftime("%Y-%m-%d"),)).fetchone()
        return row[0] if row else 0.0

    def count(self):
        with self._lock, closing(self._connect()) as con:
            return con.execute("SELECT count(*) FROM evidence").fetchone()[0]

    def flush(self):
        """Nothing is held open between calls, so the file on disk is always complete."""
