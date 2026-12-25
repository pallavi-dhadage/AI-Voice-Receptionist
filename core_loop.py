"""Multilingual core loop: Whisper auto-detect → Groq LLM → Piper TTS.

Pipeline
--------
WAV file → faster-whisper (CPU int8, base multilingual, language=None)
         → Groq openai/gpt-oss-20b (reasoning_effort=low)
         → business.json (single-tenant) OR tenant config (multi-tenant)
         → Piper TTS (EN / HI / MR voices, lazy-loaded, thread-safe lock)
         → reply.wav + SQLite row in calls.db

Multi-tenant
------------
Pass a ``TenantConfig`` to ``run_once()`` to use tenant-specific business
knowledge, voice map, and guardrails.  Omit it (or pass ``None``) to use
the legacy ``business.json`` single-tenant path unchanged.

Streaming TTS
-------------
When ``streaming-vits`` is installed *and* ``espeak-ng`` is on PATH, ``speak()``
returns audio chunks for ~100–150 ms time-to-first-audio instead of ~300 ms.
Falls back transparently to ``PiperVoice.synthesize_wav`` if unavailable.
Enable: ``sudo apt install espeak-ng``

Feature Flags (in .env)
-----------------------
STREAMING_STT=0   default  batch /process unchanged
STREAMING_STT=1            adds incremental transcription on /ws/stream

BARGE_IN=0        default  no VAD during TTS playback
BARGE_IN=1                 Silero VAD stops playback when caller speaks
                           (WebSocket path only; /process unaffected)

Usage (CLI)
-----------
    python core_loop.py mic_test.wav
    python core_loop.py mic_test.wav example        # tenant id
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
import wave
from collections.abc import Iterator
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
SUPPORTED_LANGS = set(PIPER_VOICES)
FALLBACK_LANG = "en"

# Feature flags (read once at import time)
STREAMING_STT: bool = os.environ.get("STREAMING_STT", "0").strip() == "1"
BARGE_IN: bool = os.environ.get("BARGE_IN", "0").strip() == "1"

# espeak-ng data dir bundled with piper_tts (used by streaming-vits)
_PIPER_TTS_DIR = Path(__file__).parent / ".venv/lib/python3.12/site-packages/piper_tts"
ESPEAK_DATA_DIR = str(_PIPER_TTS_DIR / "espeak-ng-data")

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
# Streaming TTS availability check (Goal 3)
# ---------------------------------------------------------------------------
_streaming_tts_available: bool = False
try:
    import shutil

    from streaming_vits.engine import StreamingTTS as _StreamingTTSClass

    if shutil.which("espeak-ng"):
        _streaming_tts_available = True
        logger.info("streaming-vits: espeak-ng found — streaming TTS enabled.")
    else:
        # Try loading a voice briefly to see if piper_phonemize path works
        try:
            _test = _StreamingTTSClass(
                model_path=PIPER_VOICES["en"],
                data_dir=ESPEAK_DATA_DIR,
                verbose=False,
            )
            _streaming_tts_available = True
            del _test
            logger.info("streaming-vits: loaded via bundled espeak data.")
        except RuntimeError:
            logger.warning(
                "streaming-vits installed but espeak-ng not on PATH. "
                "Falling back to blocking Piper TTS. "
                "To enable streaming: sudo apt install espeak-ng"
            )
except ImportError:
    logger.debug("streaming-vits not installed; using blocking Piper TTS.")

# ---------------------------------------------------------------------------
# Module-level singletons (lazy-loaded on first use)
# ---------------------------------------------------------------------------
_whisper: WhisperModel | None = None
_piper_cache: dict[str, PiperVoice] = {}
_streaming_tts_cache: dict[str, _StreamingTTSClass] = {}  # type: ignore[name-defined]
_business: dict | None = None

# espeak-ng / libespeak-ng is NOT thread-safe.  One global lock serialises all
# PiperVoice.synthesize_wav() calls (and streaming_vits synthesis) so concurrent
# requests cannot corrupt the shared internal state.
_piper_lock = threading.Lock()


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
    tenant_id: str | None = None
    source: str = "browser"
    call_id: str | None = None
    intent: str | None = None
    outcome: str = "ok"
    error: str | None = None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_models() -> tuple[WhisperModel, dict]:
    """Load (or return cached) Whisper model and business knowledge.

    Whisper is loaded once into ``_whisper`` and never reloaded per request.
    """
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
    """Return cached PiperVoice for *lang* (lazy-loaded, never reloaded).

    Falls back to English if the requested voice file is missing.
    """
    effective = lang if lang in SUPPORTED_LANGS else FALLBACK_LANG
    if effective not in _piper_cache:
        path = PIPER_VOICES[effective]
        if not Path(path).exists():
            logger.warning(
                f"Piper model missing at '{path}'. "
                f"Run: make download-models  — falling back to EN."
            )
            effective = FALLBACK_LANG
            path = PIPER_VOICES[FALLBACK_LANG]
        logger.info(f"Loading Piper voice for '{effective}': {path}")
        _piper_cache[effective] = PiperVoice.load(path)
    return _piper_cache[effective]


def _get_streaming_tts(lang: str) -> _StreamingTTSClass | None:  # type: ignore[name-defined]
    """Return cached StreamingTTS for *lang*, or None if unavailable."""
    if not _streaming_tts_available:
        return None
    effective = lang if lang in SUPPORTED_LANGS else FALLBACK_LANG
    if effective not in _streaming_tts_cache:
        model_path = PIPER_VOICES[effective]
        if not Path(model_path).exists():
            logger.warning(f"Streaming TTS: model missing at '{model_path}'")
            return None
        try:
            logger.info(f"Loading StreamingTTS for '{effective}': {model_path}")
            _streaming_tts_cache[effective] = _StreamingTTSClass(
                model_path=model_path,
                data_dir=ESPEAK_DATA_DIR,
                verbose=False,
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "StreamingTTS load failed — falling back to blocking TTS:\n"
                + traceback.format_exc()
            )
            return None
    return _streaming_tts_cache.get(effective)


def models_status() -> dict:
    """Return dict of which models are currently loaded (for /health)."""
    return {
        "whisper_loaded": _whisper is not None,
        "piper_voices_loaded": bool(_piper_cache),
        "piper_voices": list(_piper_cache.keys()),
        "streaming_tts_available": _streaming_tts_available,
        "streaming_stt_enabled": STREAMING_STT,
        "barge_in_enabled": BARGE_IN,
    }


# ---------------------------------------------------------------------------
# Database (WAL + busy_timeout + migrate_schema + tenant_usage)
# ---------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    tenant_id   TEXT,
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

_SCHEMA_TENANT_USAGE = """
CREATE TABLE IF NOT EXISTS tenant_usage (
    tenant_id       TEXT    NOT NULL,
    date            TEXT    NOT NULL,
    call_count      INTEGER NOT NULL DEFAULT 0,
    stt_ms_total    INTEGER NOT NULL DEFAULT 0,
    llm_ms_total    INTEGER NOT NULL DEFAULT 0,
    tts_ms_total    INTEGER NOT NULL DEFAULT 0,
    llm_tokens_in   INTEGER NOT NULL DEFAULT 0,
    llm_tokens_out  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, date)
)
"""

# All columns that must exist in `calls`; value is the ALTER TABLE fragment.
_REQUIRED_COLUMNS: dict[str, str] = {
    "tenant_id": "ALTER TABLE calls ADD COLUMN tenant_id TEXT",
    "stt_ms":    "ALTER TABLE calls ADD COLUMN stt_ms INTEGER",
    "llm_ms":    "ALTER TABLE calls ADD COLUMN llm_ms INTEGER",
    "tts_ms":    "ALTER TABLE calls ADD COLUMN tts_ms INTEGER",
    "total_ms":  "ALTER TABLE calls ADD COLUMN total_ms INTEGER",
    "source":    "ALTER TABLE calls ADD COLUMN source TEXT NOT NULL DEFAULT 'browser'",
    "call_id":   "ALTER TABLE calls ADD COLUMN call_id TEXT",
    "intent":    "ALTER TABLE calls ADD COLUMN intent TEXT",
}


def _connect() -> sqlite3.Connection:
    """Open a WAL-mode connection with a 5-second busy timeout."""
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def migrate_schema(conn: sqlite3.Connection) -> None:
    """Inspect existing columns and ADD any that are missing (idempotent)."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(calls)")}
    for col, stmt in _REQUIRED_COLUMNS.items():
        if col not in existing:
            logger.info(f"DB migration: adding column '{col}'")
            try:
                conn.execute(stmt)
            except sqlite3.OperationalError as exc:
                # Shouldn't happen since we checked, but guard anyway
                logger.warning(f"Migration skipped for '{col}': {exc}")


def init_db() -> None:
    """Create schema if needed, run additive migrations, enable WAL."""
    with _connect() as conn:
        conn.execute(_SCHEMA)
        conn.execute(_SCHEMA_TENANT_USAGE)
        migrate_schema(conn)
        conn.commit()


def db_ok() -> bool:
    """Return True if the database is reachable and the WAL pragma works."""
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
                   (timestamp, tenant_id, source, call_id, transcript, reply,
                    language, intent, outcome, stt_ms, llm_ms, tts_ms, total_ms)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    result.tenant_id,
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

    Uses batch inference (the default and only stable mode on this hardware).
    For streaming/incremental transcription see the ``/ws/stream`` WebSocket
    endpoint (enabled with ``STREAMING_STT=1``).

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
    """Build the Groq system prompt injecting all business.json facts.

    *biz* is either the legacy ``business.json`` dict or a tenant's
    ``business`` sub-dict — both have the same shape.
    """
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
                wait = 2**attempt  # 2 s, 4 s, 8 s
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
    raise RuntimeError("LLM call failed after all retries")  # unreachable


def speak(reply: str, lang: str, out_path: str | None = None) -> str:
    """Synthesise *reply* with Piper; write PCM to *out_path*; return the path.

    Thread safety
    -------------
    ``_piper_lock`` serialises all calls because espeak-ng (and libespeak-ng
    used internally by piper_tts) maintains global state and is not reentrant.

    Streaming TTS (Goal 3)
    ----------------------
    When ``streaming-vits`` is available, chunks are yielded as they decode,
    giving ~100–150 ms time-to-first-audio on this CPU vs ~300 ms blocking.
    For the batch ``/process`` path the chunks are simply concatenated into the
    output WAV — the caller sees no difference.  The WebSocket ``/ws/stream``
    path sends each chunk to the browser as it arrives.
    """
    if out_path is None:
        fd, out_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    stts = _get_streaming_tts(lang)
    if stts is not None:
        # Streaming path: collect all chunks, write one WAV
        with _piper_lock:
            try:
                chunks_audio: list[np.ndarray] = []
                for chunk in stts.stream(reply):
                    chunks_audio.append(chunk.audio)
                audio_array = (
                    np.concatenate(chunks_audio)
                    if chunks_audio
                    else np.zeros(0, dtype=np.float32)
                )
                # Convert float32 → int16 PCM and write WAV
                pcm = (audio_array * 32767).clip(-32768, 32767).astype(np.int16)
                with wave.open(out_path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(stts.sample_rate)
                    wf.writeframes(pcm.tobytes())
                return out_path
            except Exception:  # noqa: BLE001
                logger.warning(
                    "StreamingTTS synthesis failed — falling back to Piper:\n"
                    + traceback.format_exc()
                )
                # Fall through to blocking path below

    # Blocking fallback path (always works)
    piper = get_piper(lang)
    with _piper_lock, wave.open(out_path, "wb") as wf:
        piper.synthesize_wav(reply, wf)
    return out_path


def speak_streaming(
    reply: str, lang: str
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield ``(audio_chunk, sample_rate)`` tuples as they are decoded.

    Used by the ``/ws/stream`` WebSocket endpoint for real-time playback.
    Falls back to a single full-length chunk if streaming TTS is unavailable.

    Each chunk is a float32 numpy array in [-1, 1].
    Expected time-to-first-chunk: ~100–150 ms on CPU (streaming) vs
    ~300 ms for the blocking fallback.
    """
    stts = _get_streaming_tts(lang)
    if stts is not None:
        with _piper_lock:
            try:
                for chunk in stts.stream(reply):
                    yield chunk.audio, stts.sample_rate
                return
            except Exception:  # noqa: BLE001
                logger.warning(
                    "speak_streaming: streaming failed, switching to blocking:\n"
                    + traceback.format_exc()
                )

    # Blocking fallback: synthesise once, yield one big chunk
    piper = get_piper(lang)
    fd, buf = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    with _piper_lock, wave.open(buf, "wb") as wf:
        piper.synthesize_wav(reply, wf)
    with wave.open(buf, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sr = wf.getframerate()
    Path(buf).unlink(missing_ok=True)
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    yield audio, sr


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_once(
    wav_path: str,
    *,
    source: str = "browser",
    call_id: str | None = None,
    out_wav: str | None = None,
    tenant=None,  # TenantConfig | None — avoid import cycle; duck-typed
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
        Output WAV path; if None a temp file is created (cleaned up by caller).
    tenant:
        ``TenantConfig`` instance for multi-tenant mode, or ``None`` to use
        the legacy single-tenant ``business.json`` path.
    """
    from tenant import TenantLimitExceeded, record_usage

    init_db()
    t_total = time.perf_counter()

    # Resolve business dict and tenant-specific settings
    if tenant is not None:
        biz = tenant.business
        tenant_id = tenant.id
        fallback_msg = tenant.fallback_message
        # Respect tenant language list; default_language as hint if Whisper
        # detects something outside the allowed set
        tenant_langs = set(tenant.languages)
    else:
        _, biz = load_models()
        tenant_id = None
        fallback_msg = "I am having trouble right now. Please try again."
        tenant_langs = SUPPORTED_LANGS

    # Always ensure Whisper is loaded (even in multi-tenant mode)
    load_models()

    # Guardrail: check daily limit before spending any compute
    if tenant is not None:
        try:
            from tenant import check_daily_limit
            check_daily_limit(tenant, DB_PATH)
        except TenantLimitExceeded as exc:
            logger.warning(str(exc))
            # Synthesise the fallback message and return a limit-exceeded result
            _out = out_wav
            if _out is None:
                fd_out, _out = tempfile.mkstemp(suffix=".wav")
                os.close(fd_out)
            try:
                speak(fallback_msg, tenant.default_language, out_path=_out)
            except Exception as speak_exc:  # noqa: BLE001
                logger.warning(f"Limit-exceeded fallback TTS failed: {speak_exc}")
            result = TurnResult(
                transcript="",
                reply=fallback_msg,
                language=tenant.default_language,
                audio=_out,
                stt_ms=0, llm_ms=0, tts_ms=0, total_ms=0,
                tenant_id=tenant_id,
                source=source,
                call_id=call_id,
                outcome="limit_exceeded",
                error=str(exc),
            )
            persist(result)
            return result

    outcome = "ok"
    error_msg: str | None = None

    # STT
    t0 = time.perf_counter()
    stt_failed = False
    try:
        transcript, lang = transcribe(wav_path)
    except Exception as exc:  # noqa: BLE001
        logger.error("STT failed:\n" + traceback.format_exc())
        transcript = ""
        lang = tenant.default_language if tenant else FALLBACK_LANG
        stt_failed = True
        outcome = "error"
        error_msg = f"STT failed: {exc}"

    # For multi-tenant, constrain lang to tenant's declared languages
    if not stt_failed and tenant is not None and lang not in tenant_langs:
        logger.warning(
            f"Whisper detected '{lang}' not in tenant languages {tenant.languages}; "
            f"using default '{tenant.default_language}'"
        )
        lang = tenant.default_language
    stt_ms = int((time.perf_counter() - t0) * 1000)

    # LLM
    t0 = time.perf_counter()
    if stt_failed:
        reply = fallback_msg
    else:
        try:
            reply = ask_llm(transcript, biz, lang)
        except Exception as exc:  # noqa: BLE001
            logger.error("LLM failed:\n" + traceback.format_exc())
            reply = fallback_msg
            outcome = "error"
            error_msg = f"LLM failed: {exc}"
    llm_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(f"LLM | lang={lang} | reply={reply!r}")

    # TTS
    effective_lang = lang if lang in PIPER_VOICES else FALLBACK_LANG

    t0 = time.perf_counter()
    try:
        audio_path = speak(reply, effective_lang, out_path=out_wav)
    except Exception as exc:  # noqa: BLE001
        logger.error("TTS failed:\n" + traceback.format_exc())
        # Return result without audio rather than crashing
        audio_path = out_wav or ""
        outcome = "error"
        error_msg = f"TTS failed: {exc}"
    tts_ms = int((time.perf_counter() - t0) * 1000)

    total_ms = int((time.perf_counter() - t_total) * 1000)
    logger.info(
        f"Timings | tenant={tenant_id} stt={stt_ms}ms "
        f"llm={llm_ms}ms tts={tts_ms}ms total={total_ms}ms"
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
        tenant_id=tenant_id,
        source=source,
        call_id=call_id,
        outcome=outcome,
        error=error_msg,
    )
    persist(result)

    # Update tenant usage stats
    if tenant is not None:
        record_usage(
            tenant_id,
            DB_PATH,
            stt_ms=stt_ms,
            llm_ms=llm_ms,
            tts_ms=tts_ms,
        )

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    wav = sys.argv[1] if len(sys.argv) > 1 else "mic_test.wav"
    tenant_id = sys.argv[2] if len(sys.argv) > 2 else None
    tenant_cfg = None
    if tenant_id:
        from tenant import get_tenant
        tenant_cfg = get_tenant(tenant_id)
    r = run_once(wav, out_wav="reply.wav", tenant=tenant_cfg)
    print(json.dumps(r.model_dump(), indent=2))
