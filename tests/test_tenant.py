"""Tests for multi-tenant configuration, guardrails, and error handling."""

from __future__ import annotations

import io
import sqlite3
import time
import wave
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


def _silent_wav_bytes(num_samples: int = 8000, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_samples)
    return buf.getvalue()


class TestTenantLoader:
    def test_none_and_default_return_none(self):
        from tenant import get_tenant

        assert get_tenant(None) is None
        assert get_tenant("default") is None

    def test_load_example_tenant(self):
        from tenant import get_tenant, reload_tenant

        cfg = reload_tenant("example")
        assert cfg.id == "example"
        assert cfg.name == "Example Business"
        assert "en" in cfg.languages
        assert get_tenant("example").id == "example"

    def test_missing_tenant_raises(self):
        from tenant import TenantNotFound, get_tenant

        with pytest.raises(TenantNotFound):
            get_tenant("does-not-exist-xyz")


class TestTenantGuardrails:
    def test_record_usage_and_daily_limit(self, tmp_path):
        import core_loop
        from tenant import (
            TenantConfig,
            TenantLimitExceeded,
            check_daily_limit,
            get_today_call_count,
            record_usage,
        )

        db_path = tmp_path / "calls.db"
        orig_db = core_loop.DB_PATH
        core_loop.DB_PATH = db_path
        try:
            core_loop.init_db()
            cfg = TenantConfig(id="t1", name="Test", max_calls_per_day=2)
            assert get_today_call_count("t1", db_path) == 0
            check_daily_limit(cfg, db_path)

            record_usage("t1", db_path, stt_ms=100, llm_ms=200, tts_ms=50)
            record_usage("t1", db_path, stt_ms=150, llm_ms=250, tts_ms=60)
            assert get_today_call_count("t1", db_path) == 2

            with pytest.raises(TenantLimitExceeded):
                check_daily_limit(cfg, db_path)
        finally:
            core_loop.DB_PATH = orig_db

    def test_purge_old_rows(self, tmp_path):
        import core_loop
        from tenant import purge_old_rows

        db_path = tmp_path / "calls.db"
        orig_db = core_loop.DB_PATH
        core_loop.DB_PATH = db_path
        try:
            core_loop.init_db()
            old_ts = time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(time.time() - 40 * 86400),
            )
            new_ts = time.strftime("%Y-%m-%d %H:%M:%S")
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                "INSERT INTO calls (timestamp, tenant_id, source, outcome) VALUES (?,?,?,?)",
                (old_ts, "example", "browser", "ok"),
            )
            conn.execute(
                "INSERT INTO calls (timestamp, tenant_id, source, outcome) VALUES (?,?,?,?)",
                (new_ts, "example", "browser", "ok"),
            )
            conn.commit()
            conn.close()

            deleted = purge_old_rows(db_path)
            assert deleted == 1
        finally:
            core_loop.DB_PATH = orig_db


class TestRunOnceErrorOutcome:
    def test_stt_failure_logs_error_and_speaks_fallback(self, tmp_path, monkeypatch):
        import core_loop

        db_path = tmp_path / "calls.db"
        monkeypatch.setattr(core_loop, "DB_PATH", db_path)
        monkeypatch.setattr(core_loop, "_whisper", MagicMock())
        monkeypatch.setattr(
            core_loop,
            "_business",
            {
                "name": "Gym",
                "hours": "9-5",
                "address": "1 St",
                "services": ["x"],
                "pricing": "free",
                "faqs": {},
            },
        )
        core_loop.init_db()

        wav_in = str(tmp_path / "in.wav")
        wav_out = str(tmp_path / "out.wav")
        with wave.open(wav_in, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 800)

        with (
            patch("core_loop.transcribe", side_effect=RuntimeError("boom")),
            patch("core_loop.speak", return_value=wav_out) as mock_speak,
        ):
            res = core_loop.run_once(wav_in, out_wav=wav_out)

        assert res.outcome == "error"
        assert "boom" in (res.error or "")
        mock_speak.assert_called_once()


class TestMultiTenantAPI:
    def test_tenants_and_health_and_errors(self, tmp_path, monkeypatch):
        import app as app_module
        import core_loop
        from tenant import TenantLimitExceeded

        db_path = tmp_path / "test.db"
        monkeypatch.setattr(core_loop, "DB_PATH", db_path)
        core_loop.init_db()

        with (
            patch("app.db_ok", return_value=True),
            patch(
                "app.models_status",
                return_value={
                    "whisper_loaded": True,
                    "piper_voices_loaded": True,
                    "piper_voices": ["en"],
                    "streaming_tts_available": False,
                    "streaming_stt_enabled": False,
                    "barge_in_enabled": False,
                },
            ),
        ):
            client = TestClient(app_module.app, raise_server_exceptions=False)

            h = client.get("/health").json()
            assert "example" in h["tenants_loaded"]

            t = client.get("/tenants").json()
            assert "example" in t["tenants"]

            resp_404 = client.post(
                "/process?tenant=missing_tenant",
                files={"file": ("a.webm", _silent_wav_bytes(), "audio/webm")},
            )
            assert resp_404.status_code == 404
            assert resp_404.json()["ok"] is False

            with (
                patch("app.subprocess.run", return_value=MagicMock(returncode=0)),
                patch("app.run_once", side_effect=TenantLimitExceeded("cap reached")),
            ):
                resp_429 = client.post(
                    "/process?tenant=example",
                    files={"file": ("a.webm", _silent_wav_bytes(), "audio/webm")},
                )
            assert resp_429.status_code == 429
            assert resp_429.json()["ok"] is False
