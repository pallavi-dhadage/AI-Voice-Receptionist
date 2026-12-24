"""FastAPI endpoint tests using TestClient (mocked core_loop)."""

from __future__ import annotations

import io
import wave
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _silent_wav_bytes(num_samples: int = 8000, sample_rate: int = 16000) -> bytes:
    """Return a minimal silent 16-bit mono WAV as raw bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_samples)
    return buf.getvalue()


def _make_turn_result(tmp_path):
    """Return a TurnResult with a real (silent) audio file."""
    from core_loop import TurnResult

    wav_path = str(tmp_path / "reply.wav")
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * 100)

    return TurnResult(
        transcript="hello",
        reply="Hi",
        language="en",
        audio=wav_path,
        stt_ms=100,
        llm_ms=300,
        tts_ms=200,
        total_ms=600,
        outcome="ok",
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Return a TestClient with DB and run_once mocked."""
    import app as app_module
    import core_loop

    db_path = tmp_path / "test.db"
    monkeypatch.setattr(core_loop, "DB_PATH", db_path)
    core_loop.init_db()

    turn = _make_turn_result(tmp_path)

    with patch("app.run_once", return_value=turn), \
         patch("app.db_ok", return_value=True), \
         patch("app.models_status", return_value={
             "whisper_loaded": True,
             "piper_voices_loaded": True,
             "piper_voices": ["en"],
             "streaming_tts_available": False,
             "streaming_stt_enabled": False,
             "barge_in_enabled": False,
         }):
        from importlib import reload
        reload(app_module)
        yield TestClient(app_module.app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
class TestHealth:
    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "whisper_loaded" in body
        assert "piper_voices_loaded" in body
        assert "db_ok" in body
        assert "groq_key_present" in body

    def test_health_shape(self, client):
        body = client.get("/health").json()
        assert isinstance(body["whisper_loaded"], bool)
        assert isinstance(body["db_ok"], bool)

    def test_health_new_fields(self, client):
        """Goals 3–5: health must expose streaming/barge-in flags."""
        body = client.get("/health").json()
        assert "streaming_tts_available" in body
        assert "streaming_stt_enabled" in body
        assert "barge_in_enabled" in body


# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------
class TestIndex:
    def test_returns_html(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert b"AI Voice Receptionist" in resp.content

    def test_has_state_machine(self, client):
        resp = client.get("/")
        html = resp.content.decode()
        assert "STATES" in html
        assert "RECORDING" in html
        assert "PROCESSING" in html
        assert "ERROR" in html


# ---------------------------------------------------------------------------
# POST /process — happy path
# ---------------------------------------------------------------------------
class TestProcess:
    def test_process_success(self, client, tmp_path):
        """Upload silent audio and expect valid JSON back.

        subprocess.run (ffmpeg) is patched to succeed.
        run_once is patched so it copies a real silent WAV to the out_wav
        path that app.py allocated, ensuring Path.read_bytes() works.
        """
        import shutil

        from core_loop import TurnResult

        reply_wav = str(tmp_path / "r.wav")
        with wave.open(reply_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(b"\x00\x00" * 50)

        def _fake_run_once(wav_path, **kwargs):
            out_wav = kwargs.get("out_wav", reply_wav)
            shutil.copy(reply_wav, out_wav)
            return TurnResult(
                transcript="test", reply="OK", language="en",
                audio=out_wav,
                stt_ms=50, llm_ms=200, tts_ms=100, total_ms=350, outcome="ok",
            )

        with (
            patch("app.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("app.run_once", side_effect=_fake_run_once),
        ):
            resp = client.post(
                "/process",
                files={"file": ("input.webm", _silent_wav_bytes(), "audio/webm")},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["transcript"] == "test"
        assert body["reply"] == "OK"
        assert body["language"] == "en"
        assert "audio_b64" in body
        assert body["error"] is None
        t = body["timings"]
        assert {"stt_ms", "llm_ms", "tts_ms", "total_ms"}.issubset(t)

    def test_empty_upload_rejected(self, client):
        resp = client.post(
            "/process",
            files={"file": ("empty.webm", b"", "audio/webm")},
        )
        assert resp.status_code == 400
        assert "Empty" in resp.json()["error"]

    def test_oversized_upload_rejected(self, client):
        big = b"\x00" * (11 * 1024 * 1024)  # 11 MB
        resp = client.post(
            "/process",
            files={"file": ("big.webm", big, "audio/webm")},
        )
        assert resp.status_code == 413
        assert "large" in resp.json()["error"].lower()

    def test_wrong_mime_rejected(self, client):
        resp = client.post(
            "/process",
            files={"file": ("doc.pdf", b"%PDF-1", "application/pdf")},
        )
        assert resp.status_code == 415

    def test_runtime_error_returns_502(self, client):
        with (
            patch("app.run_once", side_effect=RuntimeError("Groq 401 Unauthorized")),
            patch("app.subprocess.run", return_value=MagicMock(returncode=0)),
        ):
            resp = client.post(
                "/process",
                files={"file": ("a.webm", _silent_wav_bytes(), "audio/webm")},
            )
        assert resp.status_code == 502
        assert "401" in resp.json()["error"]
