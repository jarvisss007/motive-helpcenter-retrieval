"""A SQLite log of every question asked, so context cost can be summed per method."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asked_at TEXT NOT NULL,
    source TEXT NOT NULL,
    question TEXT NOT NULL,
    method TEXT NOT NULL,
    k INTEGER NOT NULL,
    words INTEGER NOT NULL,
    tokens INTEGER NOT NULL,
    ms REAL NOT NULL
)
"""
SUMMARY = """
SELECT method,
       COUNT(*) AS questions,
       SUM(tokens) AS tokens,
       ROUND(AVG(tokens), 1) AS avg_tokens,
       ROUND(AVG(words), 1) AS avg_words,
       ROUND(AVG(ms), 1) AS avg_ms,
       SUM(tokens) * :price / 1000000.0 AS cost_usd
FROM queries
GROUP BY method
ORDER BY method
"""
RECENT = "SELECT id, asked_at, source, question, method, k, words, tokens, ms FROM queries ORDER BY id DESC LIMIT ?"


class QueryLog:
    """One table of questions in one SQLite file."""

    def __init__(self, path):
        """Open the file, creating it and the table when they do not exist yet."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(SCHEMA)

    def _connect(self):
        """Open a connection whose rows read like dictionaries."""
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def record(self, result, source):
        """Store one finished search and return the id of its row."""
        row = (
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            source,
            result["question"],
            result["method"],
            result["k"],
            result["words"],
            result["tokens"],
            result["ms"],
        )
        with closing(self._connect()) as db, db:
            cursor = db.execute(
                "INSERT INTO queries (asked_at, source, question, method, k, words, tokens, ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row
            )
            return cursor.lastrowid

    def summary(self, price_per_million):
        """Sum the log per method, with the cost at a price per million input tokens (None leaves cost empty)."""
        with closing(self._connect()) as db:
            rows = [dict(r) for r in db.execute(SUMMARY, {"price": price_per_million})]
            sources = dict(db.execute("SELECT source, COUNT(*) FROM queries GROUP BY source ORDER BY source").fetchall())
        return {"price_per_million": price_per_million, "rows": rows, "sources": sources}

    def recent(self, limit):
        """Return the latest questions, newest first."""
        with closing(self._connect()) as db:
            return [dict(r) for r in db.execute(RECENT, (limit,))]
