# 🎙️ AI Voice Receptionist

A local-first, multilingual voice agent that answers phone/browser queries in English, Hindi, and Marathi — built on commodity hardware with no GPU and no paid TTS service.

> Hold the button, speak, hear the answer. Under 700 lines of Python. No CUDA required.

---

## ✨ Features

- **Push-to-talk browser UI** — hold to record, release to send; full state machine (idle / recording / processing / error)
- **Multilingual STT** — `faster-whisper base` multilingual (CPU int8), auto-detects EN/HI/MR
- **Language-matched TTS** — Piper local TTS with separate voice models per language
- **Business-grounded LLM** — Groq `openai/gpt-oss-20b` with `business.json` prompt injection (no RAG, no vector DB)
- **Structured telemetry** — per-stage timings (STT / LLM / TTS) logged to SQLite `calls.db` and shown in the UI
- **Graceful errors** — Groq 429 retries with exponential backoff, 401/404 raised immediately, all temp files cleaned up

---

## 🏗️ Architecture

```
Browser (mic)
   │  WebM audio
   ▼
FastAPI /process
   │  ffmpeg → 16 kHz mono WAV
   ▼
core_loop.run_once()
   ├─ faster-whisper (CPU int8, base multilingual)
   │       language=None → auto-detect → EN / HI / MR
   ├─ Groq openai/gpt-oss-20b
   │       system prompt = business.json facts + language instruction
   └─ Piper TTS (CPU, voice per language)
           en_US-lessac-medium / hi_IN-pratham-medium / mr_IN-google-medium
   │  reply.wav + JSON
   ▼
SQLite calls.db  (WAL mode, all 13 columns per row)
```

**Linear pipeline. No streaming. No RAG. No queue.**

---

## 🧰 Tech Stack

| Layer | Choice | Reason |
|---|---|---|
| Frontend | Vanilla HTML/JS + MediaRecorder | No build step |
| Backend | FastAPI + Uvicorn | Async, minimal |
| STT | `faster-whisper` base multilingual (CPU int8) | Local, free, multilingual |
| LLM | Groq `openai/gpt-oss-20b` (`reasoning_effort=low`) | Sub-second inference |
| TTS | Piper local (CPU) | No API key, 3 language voices |
| Knowledge | `business.json` prompt injection | No RAG needed at <5 KB |
| DB | SQLite WAL | Durable, zero-dependency |
| Telephony | Plivo + pipecat-ai (skeleton) | Not currently enabled |

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.12 (venv at `.venv/`)
- `ffmpeg` system binary: `sudo apt install ffmpeg`
- PortAudio: `sudo apt install portaudio19-dev`

### 2. Setup

```bash
git clone https://github.com/pallavi-dhadage/AI-Voice-Receptionist.git
cd AI-Voice-Receptionist
make setup                   # creates .venv + installs all deps
cp .env.example .env
# Edit .env — set GROQ_API_KEY
make download-models         # downloads ~120 MB of Piper voices
```

### 3. Run

```bash
make run
# → http://localhost:8000
```

### 4. Test (CLI)

```bash
python core_loop.py mic_test.wav
# prints TurnResult JSON with transcript, reply, language, timings
```

---

## 📁 Project Structure

```
ai-voice-receptionist/
├── app.py                  # FastAPI server + browser UI HTML
├── core_loop.py            # Pipeline: transcribe → ask_llm → speak → persist
├── receptionist.py         # Plivo telephony skeleton (not enabled)
├── business.json           # Knowledge base (prompt injection)
├── tests/
│   ├── conftest.py
│   ├── test_db.py          # Schema, WAL, persist()
│   ├── test_core_loop.py   # Pipeline stages (mocked)
│   └── test_api.py         # FastAPI endpoints (TestClient)
├── models/piper/           # Piper voice .onnx files (gitignored)
├── .env.example
├── requirements.txt        # Pinned direct dependencies
├── requirements-dev.txt    # + pytest + ruff
├── Makefile                # setup / download-models / run / test / lint
├── pytest.ini
├── TRD.md
├── PRD.md
└── WBS.md
```

---

## ⚙️ Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ | From [console.groq.com](https://console.groq.com) (free tier) |
| `PUBLIC_URL` | Plivo only | e.g. `https://abc.trycloudflare.com` |
| `PLIVO_AUTH_ID` | Plivo only | Plivo account SID |
| `PLIVO_AUTH_TOKEN` | Plivo only | Plivo auth token |
| `LOG_LEVEL` | ❌ | `DEBUG` / `INFO` (default) / `WARNING` |
| `DB_PATH` | ❌ | SQLite path (default: `calls.db`) |

---

## 🌐 Multilingual Notes

### Supported Languages

| Code | Language | Piper Voice |
|---|---|---|
| `en` | English | `en_US-lessac-medium` |
| `hi` | Hindi | `hi_IN-pratham-medium` |
| `mr` | Marathi | `mr_IN-google-medium` |

### Code-Switching Limitation ⚠️

Whisper commits to a **single language per decode window** (typically one utterance). It cannot split a single sentence that mixes Hindi and English word-by-word. If a caller speaks Hinglish, Whisper will pick whichever language dominates the audio and the reply will be in that language.

**Workaround:** Encourage callers to speak consistently in one language per utterance.

### Language Fallback

If Whisper detects a language not in `{en, hi, mr}` (e.g., Tamil, Telugu), the system logs a warning and falls back to English TTS. The transcript is still returned as-is.

---

## 🩺 API Reference

### `GET /health`

```json
{
  "status": "ok",
  "whisper_loaded": true,
  "piper_voices_loaded": true,
  "piper_voices": ["en"],
  "db_ok": true,
  "groq_key_present": true
}
```

### `POST /process`

Upload an audio file (WebM, WAV, etc.) as `multipart/form-data` field `file`.

**Limits:** max 10 MB, `Content-Type` must start with `audio/`.

**Success response:**
```json
{
  "transcript": "What are your hours?",
  "reply": "We are open Monday to Saturday, 7 AM to 8 PM.",
  "language": "en",
  "audio_b64": "<base64 WAV>",
  "timings": {
    "stt_ms": 420,
    "llm_ms": 310,
    "tts_ms": 190,
    "total_ms": 920
  },
  "error": null
}
```

**Error response** (HTTP 4xx/5xx):
```json
{ "error": "Groq returned 401 Unauthorized. Check GROQ_API_KEY." }
```

---

## 🔧 Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `FATAL: GROQ_API_KEY is not set` | Missing `.env` | `cp .env.example .env` and set the key |
| Groq 401 Unauthorized | Revoked or wrong API key | Generate a new key at console.groq.com |
| Groq 429 Rate Limit | Too many requests | Auto-retried up to 3× with backoff; wait and retry manually if persists |
| `No module named 'piper'` | Missing deps | `pip install -r requirements.txt` |
| PortAudio error on mic test | `portaudio19-dev` not installed | `sudo apt install portaudio19-dev` |
| `ffmpeg: command not found` | Missing system binary | `sudo apt install ffmpeg` |
| Piper model not found | Model file missing | `make download-models` |
| Silent audio / wrong language | Whisper detected unsupported language | Speak more clearly; fallback is EN |
| `av` import error | PyAV version mismatch | Ensure `av==18.1.1` (pinned in requirements.txt) |

---

## 🧪 Running Tests

```bash
make test
# or directly:
.venv/bin/pytest -q
```

Tests mock Whisper, Groq, and Piper — no real API calls are made.

---

## 🔍 Linting

```bash
make lint
# runs ruff over app.py, core_loop.py, receptionist.py, tests/
```

---

## 🏭 Production Deployment (VPS + Gunicorn + systemd)

> This section documents how to run the receptionist as an always-on service on a Linux VPS (Ubuntu 22.04/24.04).

### 1. Install system dependencies

```bash
sudo apt update
sudo apt install -y python3.12 python3.12-venv ffmpeg portaudio19-dev
```

### 2. Deploy code and venv

```bash
cd /opt
sudo git clone https://github.com/pallavi-dhadage/AI-Voice-Receptionist.git voice-receptionist
sudo python3.12 -m venv /opt/voice-receptionist/.venv
sudo /opt/voice-receptionist/.venv/bin/pip install -r /opt/voice-receptionist/requirements.txt
# Set env vars in /opt/voice-receptionist/.env (never commit this file)
```

### 3. Install Gunicorn

```bash
sudo /opt/voice-receptionist/.venv/bin/pip install gunicorn
```

### 4. Create systemd service

```ini
# /etc/systemd/system/voice-receptionist.service
[Unit]
Description=AI Voice Receptionist
After=network.target

[Service]
User=www-data
WorkingDirectory=/opt/voice-receptionist
EnvironmentFile=/opt/voice-receptionist/.env
ExecStart=/opt/voice-receptionist/.venv/bin/gunicorn app:app \
          -k uvicorn.workers.UvicornWorker \
          -w 1 \
          --bind 127.0.0.1:8000 \
          --timeout 120 \
          --access-logfile - \
          --error-logfile -
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now voice-receptionist
sudo systemctl status voice-receptionist
```

> **Why 1 worker?** Whisper and Piper are large models loaded once per process. Multiple workers would each load a copy, exhausting RAM. If you need concurrency, run a single worker behind an async FastAPI endpoint (the current design) — FastAPI handles concurrent HTTP requests within one Uvicorn worker.

### 5. Reverse proxy (nginx)

```nginx
server {
    listen 80;
    server_name voice.yourdomain.com;
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        client_max_body_size 15m;    # allow up to 15 MB audio uploads
    }
}
```

Add HTTPS via `certbot --nginx`.

---

## 🇮🇳 India Compliance Notes

### TRAI A2P (Automated Calls)
If this system makes or receives automated calls via Plivo (or any other operator), it may be subject to TRAI regulations on commercial communications. Register your sender ID/template with the DLT platform of your telecom provider before sending messages or making automated calls.

### DPDP Act 2023 (Data Protection)
Voice call transcripts stored in `calls.db` may constitute personal data under India's Digital Personal Data Protection Act 2023. Before going live:

- Obtain explicit consent from callers before recording or transcribing.
- Disclose the purpose of data collection ("This call may be transcribed to assist your query").
- Implement a retention policy — purge rows older than your stated retention period.
- Ensure `calls.db` is not publicly accessible and is encrypted at rest if storing sensitive information.

---

## 📄 License

MIT — use it, fork it, ship it.
