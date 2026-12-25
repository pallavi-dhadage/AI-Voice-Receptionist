"""FastAPI server: browser UI + /process (batch) + /ws/stream (streaming).

Startup
-------
    uvicorn app:app --port 8000

Environment
-----------
    GROQ_API_KEY       required — validated at import time in core_loop
    LOG_LEVEL          optional, default INFO
    STREAMING_STT=1    enable incremental Whisper on /ws/stream (default 0)
    BARGE_IN=1         enable Silero VAD barge-in on /ws/stream (default 0)

Endpoints
---------
GET  /                      browser hold-to-record UI
POST /process?tenant=<id>   batch upload → JSON (tenant optional)
GET  /health                model/DB/tenant status (non-blocking)
GET  /tenants               list loaded tenant IDs
WS   /ws/stream?tenant=<id> streaming STT+TTS+barge-in (feature-flagged)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import tempfile
import time
import traceback
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger

load_dotenv()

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
    BARGE_IN,
    STREAMING_STT,
    TurnResult,
    ask_llm,
    db_ok,
    init_db,
    load_models,
    models_status,
    persist,
    run_once,
    speak_streaming,
    transcribe,
)
from core_loop import DB_PATH as _DB_PATH
from tenant import (
    TenantLimitExceeded,
    TenantNotFound,
    get_tenant,
    list_tenants,
    purge_old_rows,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_MIME_PREFIXES = ("audio/",)
# WebSocket streaming: audio chunk size accepted from browser (bytes of int16)
WS_CHUNK_BYTES = 4096        # 2048 int16 samples @ 16 kHz ≈ 128 ms
VAD_FRAME_BYTES = 512        # 256 int16 samples — Silero VAD frame size


# ---------------------------------------------------------------------------
# Silero VAD (Goal 5 — only instantiated when BARGE_IN=1)
# ---------------------------------------------------------------------------
_vad = None
if BARGE_IN:
    try:
        from pipecat.audio.vad.silero import SileroVADAnalyzer

        _vad = SileroVADAnalyzer(sample_rate=16000)
        logger.info("Silero VAD loaded for barge-in detection.")
    except Exception:  # noqa: BLE001
        logger.warning(
            "BARGE_IN=1 but Silero VAD failed to load:\n" + traceback.format_exc()
        )

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    init_db()
    logger.info("DB initialised (WAL mode, busy_timeout=5000ms).")
    # Purge old rows for each tenant (retention policy)
    deleted = purge_old_rows(_DB_PATH)
    if deleted:
        logger.info(f"Startup retention sweep: purged {deleted} old call rows.")
    yield


app = FastAPI(title="AI Voice Receptionist (Local)", version="2.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Browser UI  (Goal 8 — state machine, language badge, timings, error display)
# ---------------------------------------------------------------------------
_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Voice Receptionist</title>
<style>
  :root { --accent:#2563eb; --ok:#16a34a; --err:#dc2626; }
  *,*::before,*::after { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:system-ui,sans-serif; background:#f8fafc; color:#1e293b;
         display:flex; flex-direction:column; align-items:center;
         min-height:100vh; padding:2rem 1rem; }
  h1 { font-size:1.5rem; font-weight:700; margin-bottom:.4rem; }
  .subtitle { color:#64748b; font-size:.88rem; margin-bottom:1.75rem; }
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
    margin-top:.9rem; padding:.4rem 1rem; border-radius:9999px;
    font-size:.84rem; font-weight:500; min-width:14rem; text-align:center;
    background:#e2e8f0; color:#475569;
  }
  #statusBar.recording  { background:#fee2e2; color:#991b1b; }
  #statusBar.processing { background:#eff6ff; color:#1d4ed8; }
  #statusBar.error      { background:#fef2f2; color:var(--err); }
  #langBadge {
    display:none; margin-top:.55rem; padding:.22rem .7rem;
    border-radius:9999px; background:#dbeafe; color:#1d4ed8;
    font-size:.77rem; font-weight:600; letter-spacing:.03em;
  }
  #timings {
    display:none; margin-top:.45rem; gap:.6rem;
    justify-content:center; flex-wrap:wrap; font-size:.74rem; color:#64748b;
  }
  .chip { background:#f1f5f9; border-radius:5px; padding:.12rem .45rem; }
  #transcript, #reply {
    margin-top:1.2rem; width:100%; max-width:36rem; background:#fff;
    border-radius:.7rem; padding:.9rem 1.1rem;
    box-shadow:0 1px 4px rgba(0,0,0,.08); display:none;
  }
  #transcript { border-left:4px solid #94a3b8; }
  #reply      { border-left:4px solid var(--accent); }
  .lbl { font-size:.68rem; font-weight:700; text-transform:uppercase;
         letter-spacing:.08em; color:#94a3b8; margin-bottom:.3rem; }
  #replyText { color:#1e293b; line-height:1.6; }
  audio { margin-top:.7rem; width:100%; }
  #errorMsg {
    display:none; margin-top:.7rem; padding:.55rem .9rem; border-radius:.5rem;
    background:#fef2f2; color:var(--err); font-size:.84rem;
    max-width:36rem; width:100%;
  }
  #streamNote {
    margin-top:.4rem; font-size:.75rem; color:#94a3b8; display:none;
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
<div id="streamNote"></div>

<div id="transcript"><div class="lbl">You said</div><p id="transcriptText"></p></div>
<div id="reply"><div class="lbl">AI reply</div><p id="replyText"></p><audio id="player" controls></audio></div>
<div id="errorMsg"></div>

<script>
"use strict";

const STATES = { IDLE:"idle", RECORDING:"recording", PROCESSING:"processing", ERROR:"error" };
let state = STATES.IDLE;
let mediaRecorder = null, chunks = [], stream = null;

const recBtn        = document.getElementById("recBtn");
const statusBar     = document.getElementById("statusBar");
const langBadge     = document.getElementById("langBadge");
const timingsEl     = document.getElementById("timings");
const streamNote    = document.getElementById("streamNote");
const transcriptEl  = document.getElementById("transcript");
const transcriptTxt = document.getElementById("transcriptText");
const replyEl       = document.getElementById("reply");
const replyText     = document.getElementById("replyText");
const player        = document.getElementById("player");
const errorMsg      = document.getElementById("errorMsg");

function setState(s, msg) {
  state = s;
  statusBar.className = "";
  statusBar.classList.add(s);
  recBtn.disabled = (s === STATES.PROCESSING);
  recBtn.classList.toggle("recording", s === STATES.RECORDING);
  statusBar.textContent = msg || s.charAt(0).toUpperCase() + s.slice(1);
  errorMsg.style.display = "none";
  recBtn.textContent = s === STATES.RECORDING ? "● Release to Send" : "Hold to Record";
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
      `<span class="chip">STT ${t.stt_ms}ms</span>` +
      `<span class="chip">LLM ${t.llm_ms}ms</span>` +
      `<span class="chip">TTS ${t.tts_ms}ms</span>` +
      `<span class="chip">Total ${t.total_ms}ms</span>`;
    timingsEl.style.display = "flex";
  }
  transcriptTxt.textContent = data.transcript || "";
  transcriptEl.style.display = "block";
  replyText.textContent = data.reply || "";
  if (data.audio_b64) {
    player.src = "data:audio/wav;base64," + data.audio_b64;
    player.style.display = "block";
    player.play().catch(() => {});
  } else {
    player.style.display = "none";
  }
  replyEl.style.display = "block";
}

async function startRecording() {
  if (state !== STATES.IDLE) return;
  langBadge.style.display = "none";
  timingsEl.style.display = "none";
  streamNote.style.display = "none";
  transcriptEl.style.display = "none";
  replyEl.style.display = "none";
  errorMsg.style.display = "none";
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")
      showError("Microphone access denied. Allow mic access and reload the page.");
    else if (err.name === "NotFoundError")
      showError("No microphone found. Plug in a mic and reload.");
    else
      showError("Could not access microphone: " + err.message);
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
    if (!res.ok) showError((data && data.error) || `Server error ${res.status}`);
    else { showResult(data); setState(STATES.IDLE, "Done — ready for another question"); }
  } catch (err) {
    showError("Network error: " + err.message);
  }
}

recBtn.addEventListener("mousedown",  startRecording);
recBtn.addEventListener("mouseup",    stopRecording);
recBtn.addEventListener("mouseleave", stopRecording);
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
    """Return model/DB/tenant status (non-blocking — does NOT call Groq)."""
    ms = models_status()
    return JSONResponse(
        {
            "status": "ok",
            "whisper_loaded": ms["whisper_loaded"],
            "piper_voices_loaded": ms["piper_voices_loaded"],
            "piper_voices": ms["piper_voices"],
            "streaming_tts_available": ms["streaming_tts_available"],
            "streaming_stt_enabled": ms["streaming_stt_enabled"],
            "barge_in_enabled": ms["barge_in_enabled"],
            "db_ok": db_ok(),
            "groq_key_present": bool(os.environ.get("GROQ_API_KEY", "")),
            "tenants_loaded": list_tenants(),
        }
    )


@app.get("/tenants")
def tenants_list() -> JSONResponse:
    """Return a list of tenant IDs found in the tenants/ directory."""
    return JSONResponse({"tenants": list_tenants()})


@app.post("/process")
async def process(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    tenant: str | None = None,
) -> JSONResponse:
    """Accept a browser audio upload, run the core loop, return JSON.

    Parameters
    ----------
    file:
        Audio file (WebM, WAV, etc.) as ``multipart/form-data``.
    tenant:
        Optional tenant ID (query param: ``/process?tenant=skyline``).
        When omitted, uses the legacy single-tenant ``business.json`` path.

    Returns
    -------
    200 JSON::

        {
          "transcript": "...",
          "reply":  "...",
          "language": "en"|"hi"|"mr",
          "audio_b64": "<base64 WAV>",
          "tenant_id": "skyline"|null,
          "timings": {"stt_ms":…, "llm_ms":…, "tts_ms":…, "total_ms":…},
          "error": null
        }

    On failure the ``error`` key is non-null and ``audio_b64`` may be absent.
    """
    tmp_input: str | None = None
    tmp_wav: str | None = None
    tmp_out: str | None = None

    try:
        # Resolve tenant (None → single-tenant legacy path)
        try:
            tenant_cfg = get_tenant(tenant)
        except TenantNotFound as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        # Validate Content-Type
        content_type = file.content_type or ""
        if content_type and not any(
            content_type.startswith(p) for p in ALLOWED_MIME_PREFIXES
        ):
            return JSONResponse(
                {"ok": False, "error": f"Unsupported file type: {content_type}"},
                status_code=415,
            )

        raw = await file.read()
        if len(raw) == 0:
            return JSONResponse({"ok": False, "error": "Empty upload"}, status_code=400)
        if len(raw) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                {
                    "ok": False,
                    "error": (
                        f"Upload too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB)"
                    ),
                },
                status_code=413,
            )

        fd, tmp_input = tempfile.mkstemp(suffix=".webm")
        os.close(fd)
        Path(tmp_input).write_bytes(raw)

        fd2, tmp_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd2)
        proc = subprocess.run(  # noqa: ASYNC221
            ["ffmpeg", "-y", "-i", tmp_input, "-ar", "16000", "-ac", "1", tmp_wav],
            check=False,
            capture_output=True,
            timeout=30,
        )
        if proc.returncode != 0:
            logger.error("ffmpeg failed: " + proc.stderr.decode(errors="replace"))
            return JSONResponse(
                {"ok": False, "error": "Audio conversion failed (ffmpeg error)"},
                status_code=422,
            )

        fd3, tmp_out = tempfile.mkstemp(suffix=".wav")
        os.close(fd3)
        result = run_once(tmp_wav, out_wav=tmp_out, tenant=tenant_cfg)

        audio_b64 = base64.b64encode(Path(tmp_out).read_bytes()).decode()

        return JSONResponse(
            {
                "ok": True,
                "transcript": result.transcript,
                "reply": result.reply,
                "language": result.language,
                "audio_b64": audio_b64,
                "tenant_id": result.tenant_id,
                "timings": {
                    "stt_ms": result.stt_ms,
                    "llm_ms": result.llm_ms,
                    "tts_ms": result.tts_ms,
                    "total_ms": result.total_ms,
                },
                "error": None,
            }
        )

    except TenantLimitExceeded as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=429)

    except RuntimeError as exc:
        msg = str(exc)
        logger.error(f"/process RuntimeError: {msg}")
        return JSONResponse({"ok": False, "error": msg}, status_code=502)

    except Exception:  # noqa: BLE001
        logger.error("/process unhandled:\n" + traceback.format_exc())
        return JSONResponse(
            {"ok": False, "error": "Internal server error — check server logs"},
            status_code=500,
        )

    finally:
        for path in (tmp_input, tmp_wav, tmp_out):
            if path and Path(path).exists():
                try:
                    Path(path).unlink()
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# WebSocket streaming endpoint (Goals 4 + 5 — feature-flagged)
# ---------------------------------------------------------------------------
def _pcm_to_wav_bytes(pcm_int16: np.ndarray, sample_rate: int) -> bytes:
    """Pack a 1-D int16 numpy array into a WAV byte string."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())
    return buf.getvalue()


def _float32_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Convert float32 [-1,1] chunk to WAV bytes."""
    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    return _pcm_to_wav_bytes(pcm, sample_rate)


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket, tenant: str | None = None) -> None:
    """Real-time streaming voice turn over WebSocket.

    Protocol (all messages are JSON text frames unless noted):

    Server → Client messages
    ------------------------
    ``{"type":"ready", "streaming_stt": bool, "barge_in": bool}``
        Sent once on connect.
    ``{"type":"transcript", "text":"...", "language":"en"}``
        Sent after STT finishes.
    ``{"type":"reply_text", "text":"..."}``
        Sent after LLM finishes.
    ``{"type":"audio_chunk", "data":"<base64 WAV>", "index": N}``
        One or more audio chunks from TTS (streaming) or one large chunk
        (fallback).  Play them in order.
    ``{"type":"timings", "stt_ms":…, "llm_ms":…, "tts_ms":…, "total_ms":…}``
    ``{"type":"barge_in"}``
        Sent when VAD detects speech during TTS (BARGE_IN=1 only).
    ``{"type":"error", "message":"..."}``

    Client → Server messages
    ------------------------
    Binary frames: raw 16-bit int16 PCM @ 16 kHz, one channel.
        Stream microphone audio while recording.
    ``{"type":"end_of_speech"}`` (JSON text frame):
        Client signals end of utterance; server starts STT.
    ``{"type":"cancel"}`` (JSON text frame):
        Client cancels the current turn (e.g. during barge-in).

    Feature flags
    -------------
    STREAMING_STT=1   uses faster-whisper batch on the accumulated buffer.
                      True incremental word-by-word streaming is not yet
                      implemented (requires whisper-streaming integration).
    BARGE_IN=1        Silero VAD monitors incoming audio during TTS playback
                      and sends a ``barge_in`` event when speech is detected.
    """
    await websocket.accept()

    # Resolve tenant
    try:
        tenant_cfg = get_tenant(tenant)
    except TenantNotFound as exc:
        await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
        await websocket.close()
        return

    await websocket.send_text(
        json.dumps(
            {
                "type": "ready",
                "streaming_stt": STREAMING_STT,
                "barge_in": BARGE_IN,
            }
        )
    )

    audio_buffer: list[bytes] = []   # accumulate raw int16 PCM from client
    cancelled = False
    barge_in_detected = False

    try:
        # Phase 1: Receive audio until "end_of_speech"
        while True:
            msg = await websocket.receive()

            if msg.get("bytes"):
                audio_buffer.append(msg["bytes"])
                continue

            if "text" in msg:
                try:
                    frame = json.loads(msg["text"])
                except (json.JSONDecodeError, TypeError):
                    continue
                if frame.get("type") == "end_of_speech":
                    break
                if frame.get("type") == "cancel":
                    cancelled = True
                    break

        if cancelled or not audio_buffer:
            await websocket.close()
            return

        # Assemble PCM → 16 kHz mono WAV temp file
        raw_pcm = b"".join(audio_buffer)
        fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            pcm_array = np.frombuffer(raw_pcm, dtype=np.int16)
            with wave.open(tmp_wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm_array.tobytes())

            # Phase 2: STT (runs in thread pool to not block the event loop)
            t_total = time.perf_counter()
            t0 = time.perf_counter()
            transcript, lang = await asyncio.get_event_loop().run_in_executor(
                None, transcribe, tmp_wav
            )
            stt_ms = int((time.perf_counter() - t0) * 1000)

            await websocket.send_text(
                json.dumps({"type": "transcript", "text": transcript, "language": lang})
            )

            # Phase 3: LLM
            _, _default_biz = await asyncio.get_event_loop().run_in_executor(None, load_models)
            biz = tenant_cfg.business if tenant_cfg is not None else _default_biz
            t0 = time.perf_counter()
            reply = await asyncio.get_event_loop().run_in_executor(
                None, ask_llm, transcript, biz, lang
            )
            llm_ms = int((time.perf_counter() - t0) * 1000)

            await websocket.send_text(json.dumps({"type": "reply_text", "text": reply}))

            # Phase 4: TTS streaming + optional barge-in VAD
            t0 = time.perf_counter()
            chunk_index = 0

            async def _stream_tts() -> None:
                """Yield TTS chunks to the client, watching for barge-in."""
                nonlocal chunk_index, barge_in_detected
                # speak_streaming is a synchronous generator; wrap in executor
                loop = asyncio.get_event_loop()

                def _gen_chunks():
                    return list(speak_streaming(reply, lang))

                chunks_list = await loop.run_in_executor(None, _gen_chunks)
                for audio_arr, sr in chunks_list:
                    if barge_in_detected:
                        break
                    wav_bytes = _float32_to_wav_bytes(audio_arr, sr)
                    b64 = base64.b64encode(wav_bytes).decode()
                    await websocket.send_text(
                        json.dumps(
                            {"type": "audio_chunk", "data": b64, "index": chunk_index}
                        )
                    )
                    chunk_index += 1

            async def _watch_barge_in() -> None:
                """Listen for incoming audio frames and check VAD."""
                nonlocal barge_in_detected
                if not (BARGE_IN and _vad is not None):
                    return
                try:
                    from pipecat.audio.vad.vad_analyzer import VADState

                    while not barge_in_detected:
                        try:
                            msg = await asyncio.wait_for(
                                websocket.receive(), timeout=0.1
                            )
                        except TimeoutError:
                            continue
                        if "bytes" not in msg or not msg["bytes"]:
                            continue
                        frame_bytes = msg["bytes"]
                        # Feed VAD_FRAME_BYTES at a time
                        for i in range(0, len(frame_bytes), VAD_FRAME_BYTES):
                            chunk = frame_bytes[i : i + VAD_FRAME_BYTES]
                            if len(chunk) < VAD_FRAME_BYTES:
                                break
                            vad_state = _vad.analyze_audio(chunk)
                            if vad_state in (VADState.STARTING, VADState.SPEAKING):
                                barge_in_detected = True
                                await websocket.send_text(
                                    json.dumps({"type": "barge_in"})
                                )
                                logger.info("WS barge-in detected via Silero VAD")
                                return
                except Exception:  # noqa: BLE001
                    logger.debug("VAD watcher exited: " + traceback.format_exc())

            # Run TTS stream and barge-in watcher concurrently
            await asyncio.gather(_stream_tts(), _watch_barge_in())

            tts_ms = int((time.perf_counter() - t0) * 1000)
            total_ms = int((time.perf_counter() - t_total) * 1000)

            await websocket.send_text(
                json.dumps(
                    {
                        "type": "timings",
                        "stt_ms": stt_ms,
                        "llm_ms": llm_ms,
                        "tts_ms": tts_ms,
                        "total_ms": total_ms,
                    }
                )
            )

            # Persist to DB
            result = TurnResult(
                transcript=transcript,
                reply=reply,
                language=lang,
                audio="<ws-stream>",
                stt_ms=stt_ms,
                llm_ms=llm_ms,
                tts_ms=tts_ms,
                total_ms=total_ms,
                tenant_id=tenant_cfg.id if tenant_cfg else None,
                source="browser",
                outcome="ok" if not barge_in_detected else "barge_in",
            )
            await asyncio.get_event_loop().run_in_executor(None, persist, result)

            # Update tenant usage
            if tenant_cfg is not None:
                from core_loop import DB_PATH as _db_path
                from tenant import record_usage as _record_usage
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: _record_usage(
                        tenant_cfg.id, _db_path,
                        stt_ms=stt_ms, llm_ms=llm_ms, tts_ms=tts_ms,
                    ),
                )

        finally:
            Path(tmp_wav).unlink(missing_ok=True)

    except WebSocketDisconnect:
        logger.info("WS /ws/stream: client disconnected")
    except RuntimeError as exc:
        msg = str(exc)
        logger.error(f"WS /ws/stream RuntimeError: {msg}")
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": msg}))
        except Exception:  # noqa: BLE001
            logger.debug("WS: could not send error frame to client")
    except Exception:  # noqa: BLE001
        logger.error("WS /ws/stream unhandled:\n" + traceback.format_exc())
        try:
            await websocket.send_text(
                json.dumps(
                    {"type": "error", "message": "Internal server error"}
                )
            )
        except Exception:  # noqa: BLE001
            logger.debug("WS: could not send final error frame to client")
