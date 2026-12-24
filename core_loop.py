"""Multilingual core loop: Whisper auto-detect → Groq LLM → Piper TTS.

Pipeline
--------
WAV file → faster-whisper (CPU int8, base multilingual, language=None)
         → Groq openai/gpt-oss-20b (reasoning_effort=low)
         → business.json prompt injection (no RAG)
         → Piper TTS (EN / HI / MR voices, lazy-loaded)
         → reply.wav + SQLite row in calls.db

Usage (CLI)
-----------
    python core_loop.py mic_test.wav
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import time
import traceback
import wave
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from groq import APIStatusError, Groq
from loguru import logger
from piper import PiperVoice
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

DB_PATH = Path(os.environ.get("DB_PATH", "calls.db"))
WHISPER_MODEL_SIZE = "base"  # multilingual (not base.en)
PIPER_VOICES: dict[str, str] = {
    "en": "models/piper/en_US-lessac-medium.onnx",
    "hi": "models/piper/hi_IN-pratham-medium.onnx",
    "mr": "models/piper/mr_IN-google-medium.onnx",
}
GROQ_MODEL = "openai/gpt-oss-20b"
# Language codes that map to each supported Piper voice
SUPPORTED_LANGS = set(PIPER_VOICES)
# Fallback when Whisper detects an unsupported language (e.g. 'ta', 'te')
FALLBACK_LANG = "en"

# ---------------------------------------------------------------------------
# .env validation — fail fast on missing secrets
# ---------------------------------------------------------------------------
_GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
if not _GROQ_KEY:
    sys.exit(
        "FATAL: GROQ_API_KEY is not set. "
        "Copy .env.example → .env and add your key."
    )

# ---------------------------------------------------------------------------
# Module-level singletons (lazy-loaded on first use)
# ---------------------------------------------------------------------------
_whisper: WhisperModel | None = None
_piper_cache: dict[str, PiperVoice] = {}
_business: dict | None = None


# ---------------------------------------------------------------------------
# Pydantic result schema
# ---------------------------------------------------------------------------
class TurnResult(BaseModel):
    """Structured result returned by run_once()."""

    transcript: str
    reply: str
    language: str
    audio: str  # path to output .wav
    # Per-stage timings in milliseconds
    stt_ms: int
    llm_ms: int
    tts_ms: int
    total_ms: int
    # Optional fields
    source: str = "browser"
    call_id: str | None = None
    intent: str | None = None
    outcome: str = "ok"
    error: str | None = None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_models() -> tuple[WhisperModel, dict]:
    """Load (or return cached) Whisper model and business knowledge."""
    global _whisper, _business
    if _whisper is None:
        logger.info("Loading multilingual Whisper base (CPU int8)…")
        _whisper = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        logger.info("Whisper loaded.")
    if _business is None:
        biz_path = Path("business.json")
        if not biz_path.exists():
            raise FileNotFoundError("business.json not found")
        with biz_path.open() as fh:
            _business = json.load(fh)
    return _whisper, _business


def get_piper(lang: str) -> PiperVoice:
    """Return cached Piper voice for *lang*, falling back to English."""
    effective = lang if lang in SUPPORTED_LANGS else FALLBACK_LANG
    if effective not in _piper_cache:
        path = PIPER_VOICES[effective]
        if not Path(path).exists():
            logger.warning(f"Piper model missing at {path}, falling back to EN")
            effective = FALLBACK_LANG
            path = PIPER_VOICES[FALLBACK_LANG]
        logger.info(f"Loading Piper voice for '{effective}': {path}")
        _piper_cache[effective] = PiperVoice.load(path)
    return _piper_cache[effective]


def models_status() -> dict[str, bool]:
    """Return dict of which models are currently loaded (for /health)."""
    return {
        "whisper_loaded": _whisper is not None,
        "piper_voices_loaded": bool(_piper_cache),
        "piper_voices": list(_piper_cache.keys()),
    }


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    source      TEXT    NOT NULL DEFAULT 'browser',
    call_id     TEXT,
    transcript  TEXT,
    reply       TEXT,
    language    TEXT,
    intent      TEXT,
    outcome     TEXT,
    stt_ms      INTEGER,
    llm_ms      INTEGER,
    tts_ms      INTEGER,
    total_ms    INTEGER
)
"""

_MIGRATIONS = [
    # v1 → v2: add per-stage timing columns (idempotent via IF NOT EXISTS columns)
    "ALTER TABLE calls ADD COLUMN stt_ms INTEGER",
    "ALTER TABLE calls ADD COLUMN llm_ms INTEGER",
    "ALTER TABLE calls ADD COLUMN tts_ms INTEGER",
    "ALTER TABLE calls ADD COLUMN total_ms INTEGER",
    # v2 → v3: add source / call_id / intent
    "ALTER TABLE calls ADD COLUMN source TEXT NOT NULL DEFAULT 'browser'",
    "ALTER TABLE calls ADD COLUMN call_id TEXT",
    "ALTER TABLE calls ADD COLUMN intent TEXT",
]


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    """Create schema if needed; run additive migrations; enable WAL."""
    with _connect() as conn:
        conn.execute(_SCHEMA)
        for stmt in _MIGRATIONS:
            try:
                conn.execute(stmt)
            except sqlite3.OperationalError:
                # Column already exists — that's fine
                pass
        conn.commit()


def db_ok() -> bool:
    """Return True if the database is reachable."""
    try:
        with _connect() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:  # noqa: BLE001
        return False


def persist(result: TurnResult) -> None:
    """Write a TurnResult row to calls.db; never raises (errors are logged)."""
    try:
        with _connect() as conn:
            conn.execute(
                """INSERT INTO calls
                   (timestamp, source, call_id, transcript, reply,
                    language, intent, outcome, stt_ms, llm_ms, tts_ms, total_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    result.source,
                    result.call_id,
                    result.transcript,
                    result.reply,
                    result.language,
                    result.intent,
                    result.outcome,
                    result.stt_ms,
                    result.llm_ms,
                    result.tts_ms,
                    result.total_ms,
                ),
            )
            conn.commit()
    except Exception:  # noqa: BLE001
        logger.error("DB write failed:\n" + traceback.format_exc())


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------
def wav_to_float32(wav_path: str) -> np.ndarray:
    """Read 16-bit mono WAV → float32 array in [-1, 1]."""
    with wave.open(wav_path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0


def transcribe(wav_path: str) -> tuple[str, str]:
    """Run Whisper on *wav_path*; return (transcript, detected_lang).

    detected_lang is normalised to one of SUPPORTED_LANGS or FALLBACK_LANG.
    """
    whisper, _ = load_models()
    audio = wav_to_float32(wav_path)
    segments, info = whisper.transcribe(audio, language=None)
    text = " ".join(s.text.strip() for s in segments).strip()
    raw_lang = info.language or FALLBACK_LANG
    # Normalise: keep only the base code ('zh-cn' → 'zh') and check support
    lang = raw_lang.split("-")[0].lower()
    if lang not in SUPPORTED_LANGS:
        logger.warning(
            f"Whisper detected '{raw_lang}' (unsupported); "
            f"falling back to '{FALLBACK_LANG}'"
        )
        lang = FALLBACK_LANG
    logger.info(f"STT | lang={lang} | text={text!r}")
    return text, lang


def build_system_prompt(biz: dict, lang: str) -> str:
    """Build the Groq system prompt injecting all business.json facts."""
    lang_instruction = {
        "hi": (
            "Respond in Hindi (Devanagari script). "
            "If the caller mixes Hindi and English (Hinglish), reply in Hindi."
        ),
        "mr": (
            "Respond in Marathi (Devanagari script). "
            "If the caller mixes Marathi and English, reply in Marathi."
        ),
        "en": "Respond in English.",
    }.get(lang, "Respond in the caller's language.")
    return (
        f"You answer the phone for {biz['name']}.\n"
        f"Hours: {biz['hours']}\n"
        f"Address: {biz['address']}\n"
        f"Services: {', '.join(biz['services'])}\n"
        f"Pricing: {biz['pricing']}\n"
        f"FAQs: {json.dumps(biz['faqs'], ensure_ascii=False)}\n\n"
        f"{lang_instruction}\n"
        "Answer only from these facts. Keep replies to 1–2 short sentences. "
        "If unsure, say you will take a message."
    )


def ask_llm(text: str, biz: dict, lang: str, max_retries: int = 3) -> str:
    """Call Groq LLM with exponential-backoff retry on 429.

    Raises immediately on 401 (bad key) or 404 (bad model).
    """
    client = Groq(api_key=_GROQ_KEY)
    messages = [
        {"role": "system", "content": build_system_prompt(biz, lang)},
        {"role": "user", "content": text},
    ]
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                reasoning_effort="low",
            )
            return resp.choices[0].message.content.strip()
        except APIStatusError as exc:
            status = exc.status_code
            if status == 429:
                wait = 2 ** attempt  # 2s, 4s, 8s
                logger.warning(
                    f"Groq 429 rate-limit (attempt {attempt}/{max_retries}); "
                    f"waiting {wait}s…"
                )
                if attempt == max_retries:
                    raise
                time.sleep(wait)
            elif status == 401:
                raise RuntimeError(
                    "Groq returned 401 Unauthorized. Check GROQ_API_KEY."
                ) from exc
            elif status == 404:
                raise RuntimeError(
                    f"Groq returned 404: model '{GROQ_MODEL}' not found."
                ) from exc
            else:
                raise
    # Should be unreachable
    raise RuntimeError("LLM call failed after all retries")


def speak(reply: str, lang: str, out_path: str | None = None) -> str:
    """Synthesise *reply* with Piper; write to *out_path*; return the path."""
    if out_path is None:
        # Create a temp file so concurrent requests don't collide
        fd, out_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
    piper = get_piper(lang)
    with wave.open(out_path, "wb") as wf:
        piper.synthesize_wav(reply, wf)
    return out_path


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_once(
    wav_path: str,
    *,
    source: str = "browser",
    call_id: str | None = None,
    out_wav: str | None = None,
) -> TurnResult:
    """Run a full STT → LLM → TTS turn and return a TurnResult.

    Parameters
    ----------
    wav_path:
        Path to a 16 kHz mono WAV file.
    source:
        ``'browser'`` or ``'plivo'`` — recorded in the DB.
    call_id:
        Optional Plivo call ID or correlation ID.
    out_wav:
        Output WAV path; if None a temp file is used (cleaned up by caller).
    """
    init_db()
    t_total = time.perf_counter()
    _, biz = load_models()

    # STT
    t0 = time.perf_counter()
    transcript, lang = transcribe(wav_path)
    stt_ms = int((time.perf_counter() - t0) * 1000)

    # LLM
    t0 = time.perf_counter()
    reply = ask_llm(transcript, biz, lang)
    llm_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(f"LLM | lang={lang} | reply={reply!r}")

    # TTS
    t0 = time.perf_counter()
    audio_path = speak(reply, lang, out_path=out_wav)
    tts_ms = int((time.perf_counter() - t0) * 1000)

    total_ms = int((time.perf_counter() - t_total) * 1000)
    logger.info(
        f"Timings | stt={stt_ms}ms llm={llm_ms}ms "
        f"tts={tts_ms}ms total={total_ms}ms"
    )

    result = TurnResult(
        transcript=transcript,
        reply=reply,
        language=lang,
        audio=audio_path,
        stt_ms=stt_ms,
        llm_ms=llm_ms,
        tts_ms=tts_ms,
        total_ms=total_ms,
        source=source,
        call_id=call_id,
        outcome="ok",
    )
    persist(result)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    wav = sys.argv[1] if len(sys.argv) > 1 else "mic_test.wav"
    r = run_once(wav, out_wav="reply.wav")
    # Print JSON-serialisable dict (exclude 'audio' path → keep 'audio')
    print(json.dumps(r.model_dump(), indent=2))
