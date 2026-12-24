"""FastAPI server: browser UI + /process + /health.

Startup
-------
    uvicorn app:app --port 8000

Environment
-----------
    GROQ_API_KEY  (required — validated at import time in core_loop)
    LOG_LEVEL     (optional, default INFO)
"""

from __future__ import annotations

import base64
import os
import subprocess
import tempfile
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger

load_dotenv()

# Configure log level from env before importing core_loop (which also logs)
_LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logger.remove()
logger.add(
    lambda msg: print(msg, end=""),
    level=_LOG_LEVEL,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    colorize=True,
)

# core_loop validates GROQ_API_KEY and calls sys.exit on startup if missing
from core_loop import (
    db_ok,
    init_db,
    models_status,
    run_once,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_MIME_PREFIXES = ("audio/",)

@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    init_db()
    logger.info("DB initialised (WAL mode).")
    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="AI Voice Receptionist (Local)", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Browser UI
# ---------------------------------------------------------------------------
_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Voice Receptionist</title>
<style>
  :root { --accent:#2563eb; --ok:#16a34a; --err:#dc2626; --warn:#d97706; }
  *,*::before,*::after { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:system-ui,sans-serif; background:#f8fafc; color:#1e293b;
         display:flex; flex-direction:column; align-items:center;
         min-height:100vh; padding:2rem 1rem; }
  h1 { font-size:1.5rem; font-weight:700; margin-bottom:.5rem; }
  .subtitle { color:#64748b; font-size:.9rem; margin-bottom:2rem; }
  #recBtn {
    padding:.85rem 2.5rem; font-size:1rem; font-weight:600;
    border:none; border-radius:9999px; cursor:pointer;
    background:var(--accent); color:#fff;
    box-shadow:0 2px 8px rgba(37,99,235,.35);
    transition:background .2s, transform .1s, opacity .2s;
    user-select:none;
  }
  #recBtn:active { transform:scale(.97); }
  #recBtn.recording { background:#dc2626; }
  #recBtn:disabled { opacity:.5; cursor:not-allowed; }
  #statusBar {
    margin-top:1rem; padding:.45rem 1rem;
    border-radius:9999px; font-size:.85rem; font-weight:500;
    background:#e2e8f0; color:#475569;
    min-width:14rem; text-align:center;
  }
  #statusBar.recording { background:#fee2e2; color:#991b1b; }
  #statusBar.processing { background:#eff6ff; color:#1d4ed8; }
  #statusBar.error { background:#fef2f2; color:var(--err); }
  #langBadge {
    display:none; margin-top:.6rem;
    padding:.25rem .75rem; border-radius:9999px;
    background:#dbeafe; color:#1d4ed8;
    font-size:.78rem; font-weight:600; letter-spacing:.03em;
  }
  #timings {
    margin-top:.5rem; font-size:.75rem; color:#64748b;
    display:none; gap:.75rem; justify-content:center;
    flex-wrap:wrap;
  }
  .timing-chip {
    background:#f1f5f9; border-radius:6px;
    padding:.15rem .5rem;
  }
  #transcript, #reply {
    margin-top:1.25rem; width:100%; max-width:36rem;
    background:#fff; border-radius:.75rem;
    padding:1rem 1.25rem;
    box-shadow:0 1px 4px rgba(0,0,0,.08);
    display:none;
  }
  #transcript { border-left:4px solid #94a3b8; }
  #reply { border-left:4px solid var(--accent); }
  .label { font-size:.7rem; font-weight:700; text-transform:uppercase;
           letter-spacing:.08em; color:#94a3b8; margin-bottom:.35rem; }
  #replyText { color:#1e293b; line-height:1.6; }
  audio { margin-top:.75rem; width:100%; }
  #errorMsg {
    display:none; margin-top:.75rem; padding:.6rem 1rem;
    border-radius:.5rem; background:#fef2f2; color:var(--err);
    font-size:.85rem; max-width:36rem; width:100%;
  }
</style>
</head>
<body>
<h1>🎙️ AI Voice Receptionist</h1>
<p class="subtitle">Hold the button while speaking, then release.</p>

<button id="recBtn">Hold to Record</button>
<div id="statusBar">Idle — ready</div>
<div id="langBadge"></div>
<div id="timings"></div>

<div id="transcript"><div class="label">You said</div><p id="transcriptText"></p></div>
<div id="reply"><div class="label">AI reply</div><p id="replyText"></p><audio id="player" controls></audio></div>
<div id="errorMsg"></div>

<script>
"use strict";

// ---- State machine --------------------------------------------------------
const STATES = { IDLE:"idle", RECORDING:"recording", PROCESSING:"processing", ERROR:"error" };
let state = STATES.IDLE;
let mediaRecorder = null;
let chunks = [];
let stream = null;

const recBtn     = document.getElementById("recBtn");
const statusBar  = document.getElementById("statusBar");
const langBadge  = document.getElementById("langBadge");
const timingsEl  = document.getElementById("timings");
const transcriptEl = document.getElementById("transcript");
const transcriptText = document.getElementById("transcriptText");
const replyEl    = document.getElementById("reply");
const replyText  = document.getElementById("replyText");
const player     = document.getElementById("player");
const errorMsg   = document.getElementById("errorMsg");

function setState(s, msg) {
  state = s;
  statusBar.className = "";
  statusBar.classList.add(s);
  recBtn.disabled = (s === STATES.PROCESSING);
  recBtn.classList.toggle("recording", s === STATES.RECORDING);
  statusBar.textContent = msg || s.charAt(0).toUpperCase() + s.slice(1);
  errorMsg.style.display = "none";
  if (s === STATES.IDLE) recBtn.textContent = "Hold to Record";
  if (s === STATES.RECORDING) recBtn.textContent = "● Release to Send";
}

function showError(msg) {
  setState(STATES.ERROR, "Error");
  errorMsg.style.display = "block";
  errorMsg.textContent = msg;
}

function showResult(data) {
  if (data.error) { showError("Server: " + data.error); return; }

  if (data.language) {
    const labels = { en:"English 🇬🇧", hi:"Hindi 🇮🇳", mr:"Marathi 🇮🇳" };
    langBadge.textContent = "Detected: " + (labels[data.language] || data.language);
    langBadge.style.display = "inline-block";
  }

  if (data.timings) {
    const t = data.timings;
    timingsEl.innerHTML =
      `<span class="timing-chip">STT ${t.stt_ms}ms</span>` +
      `<span class="timing-chip">LLM ${t.llm_ms}ms</span>` +
      `<span class="timing-chip">TTS ${t.tts_ms}ms</span>` +
      `<span class="timing-chip">Total ${t.total_ms}ms</span>`;
    timingsEl.style.display = "flex";
  }

  transcriptText.textContent = data.transcript || "";
  transcriptEl.style.display = "block";

  replyText.textContent = data.reply || "";
  if (data.audio_b64) {
    player.src = "data:audio/wav;base64," + data.audio_b64;
    player.style.display = "block";
    player.play().catch(() => {});   // autoplay may be blocked — user can click
  } else {
    player.style.display = "none";
  }
  replyEl.style.display = "block";
}

// ---- Recording controls --------------------------------------------------
async function startRecording() {
  if (state !== STATES.IDLE) return;
  langBadge.style.display = "none";
  timingsEl.style.display = "none";
  transcriptEl.style.display = "none";
  replyEl.style.display = "none";
  errorMsg.style.display = "none";
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      showError("Microphone access denied. Allow mic access and reload the page.");
    } else if (err.name === "NotFoundError") {
      showError("No microphone found. Plug in a mic and reload.");
    } else {
      showError("Could not access microphone: " + err.message);
    }
    return;
  }
  chunks = [];
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
  mediaRecorder.onstop = sendAudio;
  mediaRecorder.start();
  setState(STATES.RECORDING, "Recording… release to send");
}

function stopRecording() {
  if (state !== STATES.RECORDING) return;
  if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
}

async function sendAudio() {
  setState(STATES.PROCESSING, "Processing…");
  const blob = new Blob(chunks, { type: "audio/webm" });
  const fd   = new FormData();
  fd.append("file", blob, "input.webm");
  try {
    const res  = await fetch("/process", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      showError((data && data.error) || `Server error ${res.status}`);
    } else {
      showResult(data);
      setState(STATES.IDLE, "Done — ready for another question");
    }
  } catch (err) {
    showError("Network error: " + err.message);
  }
}

// Mouse events
recBtn.addEventListener("mousedown",  startRecording);
recBtn.addEventListener("mouseup",    stopRecording);
recBtn.addEventListener("mouseleave", stopRecording);
// Touch events
recBtn.addEventListener("touchstart", e => { e.preventDefault(); startRecording(); }, { passive:false });
recBtn.addEventListener("touchend",   e => { e.preventDefault(); stopRecording(); }, { passive:false });
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(_HTML)


@app.get("/health")
def health() -> JSONResponse:
    ms = models_status()
    groq_key_present = bool(os.environ.get("GROQ_API_KEY", ""))
    return JSONResponse(
        {
            "status": "ok",
            "whisper_loaded": ms["whisper_loaded"],
            "piper_voices_loaded": ms["piper_voices_loaded"],
            "piper_voices": ms["piper_voices"],
            "db_ok": db_ok(),
            "groq_key_present": groq_key_present,
        }
    )


@app.post("/process")
async def process(request: Request, file: UploadFile = File(...)) -> JSONResponse:  # noqa: B008
    """Accept a browser audio upload, run the core loop, return JSON.

    Returns
    -------
    200 JSON::

        {
          "transcript": "...",
          "reply": "...",
          "language": "en"|"hi"|"mr",
          "audio_b64": "<base64 WAV>",
          "timings": {"stt_ms":…, "llm_ms":…, "tts_ms":…, "total_ms":…},
          "error": null
        }

    On failure the ``error`` key is non-null and ``audio_b64`` may be absent.
    """
    tmp_input: str | None = None
    tmp_wav: str | None = None
    tmp_out: str | None = None

    try:
        # --- Validate Content-Type (audio/* or unset from browser FormData) ---
        content_type = file.content_type or ""
        if content_type and not any(
            content_type.startswith(p) for p in ALLOWED_MIME_PREFIXES
        ):
            return JSONResponse(
                {"error": f"Unsupported file type: {content_type}"},
                status_code=415,
            )

        # --- Read and check size ---
        raw = await file.read()
        if len(raw) == 0:
            return JSONResponse({"error": "Empty upload"}, status_code=400)
        if len(raw) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                {"error": f"Upload too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB)"},
                status_code=413,
            )

        # --- Write input to temp file ---
        fd, tmp_input = tempfile.mkstemp(suffix=".webm")
        os.close(fd)
        Path(tmp_input).write_bytes(raw)

        # --- Convert to 16 kHz mono WAV ---
        fd2, tmp_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd2)
        proc = subprocess.run(  # noqa: ASYNC221
            [
                "ffmpeg", "-y", "-i", tmp_input,
                "-ar", "16000", "-ac", "1",
                tmp_wav,
            ],
            check=False,
            capture_output=True,
            timeout=30,
        )
        if proc.returncode != 0:
            logger.error("ffmpeg failed: " + proc.stderr.decode(errors="replace"))
            return JSONResponse(
                {"error": "Audio conversion failed (ffmpeg error)"},
                status_code=422,
            )

        # --- Core loop ---
        fd3, tmp_out = tempfile.mkstemp(suffix=".wav")
        os.close(fd3)
        result = run_once(tmp_wav, out_wav=tmp_out)

        # --- Encode audio ---
        audio_b64 = base64.b64encode(Path(tmp_out).read_bytes()).decode()

        return JSONResponse(
            {
                "transcript": result.transcript,
                "reply": result.reply,
                "language": result.language,
                "audio_b64": audio_b64,
                "timings": {
                    "stt_ms": result.stt_ms,
                    "llm_ms": result.llm_ms,
                    "tts_ms": result.tts_ms,
                    "total_ms": result.total_ms,
                },
                "error": None,
            }
        )

    except RuntimeError as exc:
        # Known errors from ask_llm (401, 404, rate-limit exhausted)
        msg = str(exc)
        logger.error(f"/process RuntimeError: {msg}")
        return JSONResponse({"error": msg}, status_code=502)

    except Exception:  # noqa: BLE001
        logger.error("/process unhandled:\n" + traceback.format_exc())
        return JSONResponse(
            {"error": "Internal server error — check server logs"},
            status_code=500,
        )

    finally:
        # Always clean up temp files
        for path in (tmp_input, tmp_wav, tmp_out):
            if path and Path(path).exists():
                try:
                    Path(path).unlink()
                except OSError:
                    pass
