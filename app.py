"""FastAPI + browser UI wrapper around core_loop."""

import base64
import tempfile
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from core_loop import run_once

app = FastAPI(title="AI Voice Receptionist (Local)")

HTML = """<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>AI Voice Receptionist</title></head>
<body>
<h2>AI Voice Receptionist (Local)</h2>
<button id="rec">Hold to Record</button>
<p id="status">Idle</p>
<div id="out"></div>
<script>
let mediaRecorder, chunks = [];
const btn = document.getElementById("rec");
const status = document.getElementById("status");
const out = document.getElementById("out");

btn.onmousedown = async () => {
  const stream = await navigator.mediaDevices.getUserMedia({audio: true});
  mediaRecorder = new MediaRecorder(stream);
  chunks = [];
  mediaRecorder.ondataavailable = e => chunks.push(e.data);
  mediaRecorder.onstop = async () => {
    status.innerText = "Processing...";
    const blob = new Blob(chunks, {type: "audio/webm"});
    const fd = new FormData();
    fd.append("file", blob, "input.webm");
    const res = await fetch("/process", {method: "POST", body: fd});
    const data = await res.json();
    status.innerText = "Done (" + data.elapsed + "s)";
    out.innerHTML = `<p><b>You:</b> ${data.transcript}</p>
                     <p><b>AI:</b> ${data.reply}</p>
                     <audio controls src="data:audio/wav;base64,${data.audio_b64}"></audio>`;
    stream.getTracks().forEach(t => t.stop());
  };
  mediaRecorder.start();
  status.innerText = "Recording...";
};

btn.onmouseup = () => {
  if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
};
</script>
</body>
</html>"""


@app.get("/")
def index():
    return HTMLResponse(HTML)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process")
async def process(file: UploadFile = File(...)):
    raw = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    # Convert webm -> wav via ffmpeg for Whisper/Piper compatibility
    import subprocess
    wav_path = tmp_path + ".wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", tmp_path, "-ar", "16000", "-ac", "1", wav_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    result = run_once(wav_path)
    with open(result["audio"], "rb") as f:
        result["audio_b64"] = base64.b64encode(f.read()).decode()
    return JSONResponse(result)
