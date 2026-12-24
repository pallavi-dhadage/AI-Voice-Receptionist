"""Tests for core_loop pipeline stages (mocked Whisper + Groq + Piper)."""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_wav(path: str, num_samples: int = 8000, sample_rate: int = 16000) -> None:
    """Write a silent 16-bit mono WAV file for testing."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_samples)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def tmp_wav(tmp_path):
    p = str(tmp_path / "test.wav")
    _make_wav(p)
    return p


@pytest.fixture()
def tmp_db(tmp_path, monkeypatch):
    import core_loop
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(core_loop, "DB_PATH", db_path)
    core_loop.init_db()
    return str(db_path)


# ---------------------------------------------------------------------------
# wav_to_float32
# ---------------------------------------------------------------------------
class TestWavToFloat32:
    def test_shape_and_range(self, tmp_wav):
        from core_loop import wav_to_float32
        arr = wav_to_float32(tmp_wav)
        assert arr.dtype == np.float32
        assert arr.shape == (8000,)
        assert arr.min() >= -1.0
        assert arr.max() <= 1.0


# ---------------------------------------------------------------------------
# build_system_prompt
# ---------------------------------------------------------------------------
class TestBuildSystemPrompt:
    def _biz(self):
        return {
            "name": "Test Gym",
            "hours": "9-5",
            "address": "1 Main St",
            "services": ["coaching"],
            "pricing": "Free",
            "faqs": {"parking": "yes"},
        }

    def test_english_prompt(self):
        from core_loop import build_system_prompt
        prompt = build_system_prompt(self._biz(), "en")
        assert "Test Gym" in prompt
        assert "English" in prompt

    def test_hindi_prompt(self):
        from core_loop import build_system_prompt
        prompt = build_system_prompt(self._biz(), "hi")
        assert "Hindi" in prompt

    def test_marathi_prompt(self):
        from core_loop import build_system_prompt
        prompt = build_system_prompt(self._biz(), "mr")
        assert "Marathi" in prompt

    def test_unknown_lang_fallback(self):
        from core_loop import build_system_prompt
        prompt = build_system_prompt(self._biz(), "xx")
        # Should not crash and should include the business name
        assert "Test Gym" in prompt


# ---------------------------------------------------------------------------
# transcribe (mocked Whisper)
# ---------------------------------------------------------------------------
class TestTranscribe:
    def _mock_whisper(self, text: str, lang: str):
        seg = SimpleNamespace(text=text)
        info = SimpleNamespace(language=lang)
        wm = MagicMock()
        wm.transcribe.return_value = ([seg], info)
        return wm

    def test_basic_transcription(self, tmp_wav, monkeypatch):
        import core_loop
        monkeypatch.setattr(core_loop, "_whisper", self._mock_whisper("Hello world", "en"))
        monkeypatch.setattr(core_loop, "_business", {})
        text, lang = core_loop.transcribe(tmp_wav)
        assert text == "Hello world"
        assert lang == "en"

    def test_hindi_detection(self, tmp_wav, monkeypatch):
        import core_loop
        monkeypatch.setattr(core_loop, "_whisper", self._mock_whisper("नमस्ते", "hi"))
        monkeypatch.setattr(core_loop, "_business", {})
        _, lang = core_loop.transcribe(tmp_wav)
        assert lang == "hi"

    def test_unsupported_lang_falls_back_to_en(self, tmp_wav, monkeypatch):
        import core_loop
        monkeypatch.setattr(core_loop, "_whisper", self._mock_whisper("some text", "ta"))
        monkeypatch.setattr(core_loop, "_business", {})
        _, lang = core_loop.transcribe(tmp_wav)
        assert lang == "en"

    def test_none_lang_falls_back_to_en(self, tmp_wav, monkeypatch):
        import core_loop
        monkeypatch.setattr(core_loop, "_whisper", self._mock_whisper("text", None))
        monkeypatch.setattr(core_loop, "_business", {})
        _, lang = core_loop.transcribe(tmp_wav)
        assert lang == "en"


# ---------------------------------------------------------------------------
# ask_llm (mocked Groq)
# ---------------------------------------------------------------------------
class TestAskLlm:
    def _make_resp(self, content: str):
        msg = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=msg)
        return SimpleNamespace(choices=[choice])

    def _biz(self):
        return {
            "name": "Gym",
            "hours": "9-5",
            "address": "1 St",
            "services": ["x"],
            "pricing": "free",
            "faqs": {},
        }

    def test_returns_reply(self, monkeypatch):
        from core_loop import ask_llm
        with patch("core_loop.Groq") as MockGroq:
            instance = MockGroq.return_value
            instance.chat.completions.create.return_value = self._make_resp("Sure thing!")
            reply = ask_llm("What are your hours?", self._biz(), "en")
        assert reply == "Sure thing!"

    def test_retries_on_429(self, monkeypatch):
        from groq import APIStatusError

        from core_loop import ask_llm
        with patch("core_loop.Groq") as MockGroq, patch("time.sleep"):
            instance = MockGroq.return_value
            # Fail twice with 429, succeed on third attempt
            err = APIStatusError(
                "rate limit", response=MagicMock(status_code=429), body={}
            )
            instance.chat.completions.create.side_effect = [
                err, err, self._make_resp("OK after retry")
            ]
            reply = ask_llm("hi", self._biz(), "en", max_retries=3)
        assert reply == "OK after retry"

    def test_raises_on_401(self):
        from groq import APIStatusError

        from core_loop import ask_llm
        with patch("core_loop.Groq") as MockGroq:
            instance = MockGroq.return_value
            instance.chat.completions.create.side_effect = APIStatusError(
                "unauthorized", response=MagicMock(status_code=401), body={}
            )
            with pytest.raises(RuntimeError, match="401"):
                ask_llm("hi", self._biz(), "en")

    def test_raises_on_404(self):
        from groq import APIStatusError

        from core_loop import ask_llm
        with patch("core_loop.Groq") as MockGroq:
            instance = MockGroq.return_value
            instance.chat.completions.create.side_effect = APIStatusError(
                "not found", response=MagicMock(status_code=404), body={}
            )
            with pytest.raises(RuntimeError, match="404"):
                ask_llm("hi", self._biz(), "en")


# ---------------------------------------------------------------------------
# speak (mocked Piper)
# ---------------------------------------------------------------------------
class TestSpeak:
    def test_creates_wav_file(self, tmp_path, monkeypatch):
        import core_loop

        def _fake_synthesize(reply, wf):
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(b"\x00\x00" * 100)

        mock_voice = MagicMock()
        mock_voice.synthesize_wav.side_effect = _fake_synthesize
        monkeypatch.setattr(core_loop, "_piper_cache", {"en": mock_voice})

        out = str(tmp_path / "out.wav")
        result = core_loop.speak("Hello", "en", out_path=out)
        assert result == out
        assert Path(out).exists()


# ---------------------------------------------------------------------------
# run_once integration (fully mocked)
# ---------------------------------------------------------------------------
class TestRunOnce:
    def test_run_once_returns_turn_result(self, tmp_wav, tmp_db, monkeypatch):
        import core_loop
        from core_loop import TurnResult

        # Mock transcribe
        monkeypatch.setattr(core_loop, "_whisper", MagicMock())
        monkeypatch.setattr(core_loop, "_business", {
            "name": "Gym", "hours": "9-5", "address": "1 St",
            "services": ["x"], "pricing": "free", "faqs": {},
        })

        with patch("core_loop.transcribe", return_value=("hello", "en")), \
             patch("core_loop.ask_llm", return_value="Hi there"), \
             patch("core_loop.speak", return_value=tmp_wav):
            result = core_loop.run_once(tmp_wav)

        assert isinstance(result, TurnResult)
        assert result.transcript == "hello"
        assert result.reply == "Hi there"
        assert result.language == "en"
        assert result.outcome == "ok"
        assert result.stt_ms >= 0
        assert result.llm_ms >= 0
        assert result.tts_ms >= 0
        assert result.total_ms >= 0
