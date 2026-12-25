"""Tests for database schema, WAL mode, and persist()."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=5)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def tmp_db(tmp_path, monkeypatch):
    """Return a temporary DB path and patch core_loop to use it."""
    db_file = str(tmp_path / "test_calls.db")
    # Patch DB_PATH before importing anything that reads it
    import core_loop
    monkeypatch.setattr(core_loop, "DB_PATH", Path(db_file))
    core_loop.init_db()
    return db_file


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestSchema:
    def test_all_expected_columns(self, tmp_db):
        conn = _connect(tmp_db)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(calls)")}
        expected = {
            "id", "timestamp", "tenant_id", "source", "call_id",
            "transcript", "reply", "language",
            "intent", "outcome",
            "stt_ms", "llm_ms", "tts_ms", "total_ms",
        }
        assert expected.issubset(cols), f"Missing columns: {expected - cols}"

    def test_tenant_usage_table_exists(self, tmp_db):
        conn = _connect(tmp_db)
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        assert "tenant_usage" in tables

    def test_tenant_usage_columns(self, tmp_db):
        conn = _connect(tmp_db)
        cols = {row[1] for row in conn.execute("PRAGMA table_info(tenant_usage)")}
        expected = {
            "tenant_id", "date", "call_count",
            "stt_ms_total", "llm_ms_total", "tts_ms_total",
            "llm_tokens_in", "llm_tokens_out",
        }
        assert expected.issubset(cols)

    def test_wal_mode(self, tmp_db):
        conn = _connect(tmp_db)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"

    def test_autoincrement_pk(self, tmp_db):
        conn = _connect(tmp_db)
        for _ in range(3):
            conn.execute(
                "INSERT INTO calls (timestamp, source, outcome) VALUES (?,?,?)",
                (time.strftime("%Y-%m-%d %H:%M:%S"), "test", "ok"),
            )
        conn.commit()
        rows = conn.execute("SELECT id FROM calls ORDER BY id").fetchall()
        assert [r[0] for r in rows] == [1, 2, 3]


class TestPersist:
    def test_persist_writes_row(self, tmp_db):
        from core_loop import TurnResult, persist

        result = TurnResult(
            transcript="hello",
            reply="Hi there",
            language="en",
            audio="/tmp/test.wav",
            stt_ms=120,
            llm_ms=400,
            tts_ms=250,
            total_ms=770,
            source="browser",
            outcome="ok",
        )
        persist(result)

        conn = _connect(tmp_db)
        row = conn.execute(
            "SELECT transcript, reply, language, stt_ms, llm_ms, tts_ms, total_ms "
            "FROM calls WHERE transcript=?",
            ("hello",),
        ).fetchone()
        assert row is not None
        assert row[0] == "hello"
        assert row[1] == "Hi there"
        assert row[2] == "en"
        assert row[3] == 120
        assert row[4] == 400
        assert row[5] == 250
        assert row[6] == 770

    def test_persist_bad_path_does_not_raise(self, tmp_db, monkeypatch):
        """persist() must never raise — it should log instead."""
        import core_loop
        from core_loop import TurnResult, persist

        # Point DB at an unwritable path
        monkeypatch.setattr(core_loop, "DB_PATH", Path("/no/such/dir/x.db"))
        result = TurnResult(
            transcript="x", reply="y", language="en",
            audio="/tmp/x.wav",
            stt_ms=1, llm_ms=1, tts_ms=1, total_ms=3,
        )
        # Must not raise
        persist(result)

    def test_db_ok_returns_true(self, tmp_db):
        from core_loop import db_ok
        assert db_ok() is True

    def test_db_ok_returns_false_on_bad_path(self, monkeypatch):
        import core_loop
        from core_loop import db_ok
        monkeypatch.setattr(core_loop, "DB_PATH", Path("/no/such/dir/bad.db"))
        assert db_ok() is False
