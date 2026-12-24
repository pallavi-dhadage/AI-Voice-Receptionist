# Technical Requirements Document (TRD)
## AI Voice Receptionist — Architecture & Implementation Spec

### 1. Architecture Overview

```
Browser (mic) / Plivo PSTN
    │
    ▼
FastAPI /process  (app.py)
    │  ffmpeg → 16 kHz mono WAV  │  MIME + size validation
    ▼
core_loop.run_once()
    ├─ load_models()       faster-whisper base multilingual (CPU int8)
    ├─ transcribe()        language=None → auto-detect → EN / HI / MR
    ├─ ask_llm()           Groq openai/gpt-oss-20b, reasoning_effort=low
    │                      exponential-backoff retry on 429 (max 3×)
    ├─ speak()             Piper TTS, lazy per-language cache
    └─ persist()           SQLite WAL, never raises
    │
    ▼
calls.db  (SQLite WAL)
```

---

### 2. Unified SQLite Schema (`calls.db`)

```sql
CREATE TABLE IF NOT EXISTS calls (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,          -- UTC, 'YYYY-MM-DD HH:MM:SS'
    source      TEXT    NOT NULL DEFAULT 'browser',  -- 'browser' | 'plivo'
    call_id     TEXT,                      -- Plivo call UUID or NULL
    transcript  TEXT,                      -- caller utterance
    reply       TEXT,                      -- AI response
    language    TEXT,                      -- 'en' | 'hi' | 'mr'
    intent      TEXT,                      -- NULL (future use)
    outcome     TEXT,                      -- 'ok' | error description
    stt_ms      INTEGER,                   -- Whisper stage ms
    llm_ms      INTEGER,                   -- Groq stage ms
    tts_ms      INTEGER,                   -- Piper stage ms
    total_ms    INTEGER                    -- wall-clock ms for full run_once()
);
```

**WAL mode** is set via `PRAGMA journal_mode=WAL` on every connection.

**Additive migrations** — the `init_db()` function runs `ALTER TABLE … ADD COLUMN IF NOT EXISTS`-equivalent logic (catching `sqlite3.OperationalError` for idempotency) so existing databases with the old 5-column schema are upgraded automatically.

---

### 3. Stack

| Component | Spec |
|---|---|
| **Hardware** | Lenovo ThinkPad E14 Gen 2, i5-1135G7, 16 GB RAM, no CUDA |
| **OS** | Pop!_OS 24.04 (Ubuntu-based) |
| **Python** | 3.12.3, venv at `.venv/` |
| **Web framework** | FastAPI 0.168.4 + Uvicorn 0.58.0 |
| **STT** | `faster-whisper` 1.2.1, model `base` multilingual, CPU int8 |
| **LLM** | Groq `openai/gpt-oss-20b`, `reasoning_effort=low` |
| **TTS** | `piper-tts` 1.9.2, three ONNX models (EN / HI / MR) |
| **Knowledge** | `business.json` prompt injection — no RAG, no vector DB |
| **DB** | SQLite WAL, path configurable via `DB_PATH` env var |
| **Telephony** | `plivo-voice-agent` 0.2.2 (skeleton, not currently enabled) |
| **Linter** | `ruff` 0.11.x |
| **Tests** | `pytest` 8.4 + `httpx` (FastAPI TestClient) |

---

### 4. Environment Variables

| Variable | Required | Default | Notes |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ | — | Validated on startup; `sys.exit` if missing |
| `PUBLIC_URL` | Plivo only | — | Cloudflare / ngrok tunnel URL |
| `PLIVO_AUTH_ID` | Plivo only | — | |
| `PLIVO_AUTH_TOKEN` | Plivo only | — | |
| `LOG_LEVEL` | ❌ | `INFO` | Passed to loguru |
| `DB_PATH` | ❌ | `calls.db` | Absolute or relative path |

---

### 5. Audio Specification

| Parameter | Value |
|---|---|
| Browser upload format | `audio/webm` (MediaRecorder default) |
| Conversion | `ffmpeg -ar 16000 -ac 1` → 16 kHz mono WAV |
| Whisper input | float32 numpy array, range [-1, 1] |
| Piper output | 16-bit mono WAV (22.05 kHz native; resampled if needed) |
| Max upload size | 10 MB |
| ffmpeg timeout | 30 s |

---

### 6. `TurnResult` Pydantic Model

```python
class TurnResult(BaseModel):
    transcript: str
    reply: str
    language: str          # 'en' | 'hi' | 'mr'
    audio: str             # path to output WAV
    stt_ms: int
    llm_ms: int
    tts_ms: int
    total_ms: int
    source: str = "browser"
    call_id: Optional[str] = None
    intent: Optional[str] = None
    outcome: str = "ok"
    error: Optional[str] = None
```

---

### 7. Error Handling

| Error | Behaviour |
|---|---|
| Missing `GROQ_API_KEY` | `sys.exit` on startup with clear message |
| Groq 429 | Exponential backoff (2s, 4s, 8s), max 3 retries, then raises |
| Groq 401 | Raises `RuntimeError` immediately |
| Groq 404 | Raises `RuntimeError` immediately (bad model name) |
| ffmpeg failure | Returns HTTP 422 with `{"error": "Audio conversion failed"}` |
| Upload too large (>10 MB) | Returns HTTP 413 |
| Wrong MIME type | Returns HTTP 415 |
| `persist()` DB error | Logged with traceback; never crashes the server |
| Piper model missing | Falls back to English voice; logs warning |
| Unsupported Whisper lang | Falls back to `en`; logs warning |

---

### 8. Latency Budget (CPU, ThinkPad E14 Gen 2)

| Stage | Typical |
|---|---|
| ffmpeg conversion | ~100 ms |
| Whisper STT (base, ~5 s audio) | ~600–900 ms |
| Groq LLM (gpt-oss-20b, low effort) | ~200–500 ms |
| Piper TTS (medium, 1–2 sentences) | ~150–300 ms |
| **Total end-to-end** | **~1.0–1.7 s** |

---

### 9. Multilingual — Code-Switching Limitation

Whisper assigns a **single language label per decode window** (one continuous audio segment). It does not split Hinglish or Marathi–English sentences at the token level. If the dominant language is ambiguous, Whisper may misdetect the language.

This is a fundamental constraint of the Whisper model design and cannot be fixed at the application level without switching to a word-level multilingual segmenter.

---

### 10. Known Gaps (Future Work)

- **Plivo telephony path** not wired to `core_loop.run_once()` — `receptionist.py` uses a separate Pipecat pipeline with `base.en` Whisper (English only). Unifying these is deferred to the telephony sprint.
- **Streaming TTS** — Piper generates the full reply before sending. Streaming would reduce perceived latency by ~300 ms but requires a WebSocket transport change.
- **Conversation memory** — each call is stateless. A Redis or in-memory session store would enable multi-turn context.
- **RAG** — not needed while `business.json` is under 5 KB. Add when multi-tenant or knowledge base exceeds ~50 KB.
- **Rate limiting** — no per-IP rate limit on `/process`. Add `slowapi` or nginx `limit_req` before exposing to the public internet.
