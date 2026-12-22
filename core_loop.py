"""Core local AI pipeline: Whisper STT -> Groq gpt-oss-20b -> Piper TTS."""

import json
import os
import sqlite3
import time
import wave
import numpy as np
from groq import Groq
from faster_whisper import WhisperModel
from piper import PiperVoice
from loguru import logger

DB_PATH = "calls.db"
WHISPER_MODEL = "base.en"
PIPER_MODEL = "models/piper/en_US-lessac-medium.onnx"
GROQ_MODEL = "openai/gpt-oss-20b"

_whisper = None
_piper = None
_business = None


def load_models():
    global _whisper, _piper, _business
    if _whisper is None:
        logger.info("Loading Whisper base.en...")
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    if _piper is None:
        logger.info("Loading Piper voice...")
        _piper = PiperVoice.load(PIPER_MODEL)
    if _business is None:
        with open("business.json") as f:
            _business = json.load(f)
    return _whisper, _piper, _business


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            transcript TEXT,
            reply TEXT,
            outcome TEXT
        )"""
    )
    conn.commit()
    return conn


def build_system_prompt(biz):
    return (
        f"You answer the phone for {biz['name']}.\n"
        f"Hours: {biz['hours']}\n"
        f"Address: {biz['address']}\n"
        f"Services: {', '.join(biz['services'])}\n"
        f"Pricing: {biz['pricing']}\n"
        f"FAQs: {json.dumps(biz['faqs'])}\n\n"
        "Answer only from these facts. Keep replies to 1-2 short sentences. "
        "If unsure, say you'll take a message."
    )


def wav_to_float32(wav_path):
    with wave.open(wav_path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype("float32") / 32768.0


def transcribe(wav_path):
    whisper, _, _ = load_models()
    audio = wav_to_float32(wav_path)
    segments, _ = whisper.transcribe(audio)
    return " ".join(s.text.strip() for s in segments).strip()


def ask_llm(text, biz):
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": build_system_prompt(biz)},
            {"role": "user", "content": text},
        ],
        reasoning_effort="low",
    )
    return resp.choices[0].message.content.strip()


def speak(reply, out_path="reply.wav"):
    _, piper, _ = load_models()
    with wave.open(out_path, "wb") as wf:
        piper.synthesize_wav(reply, wf)
    return out_path


def run_once(wav_path):
    t0 = time.time()
    _, _, biz = load_models()
    transcript = transcribe(wav_path)
    logger.info(f"Transcript: {transcript}")
    reply = ask_llm(transcript, biz)
    logger.info(f"Reply: {reply}")
    out = speak(reply)
    elapsed = round(time.time() - t0, 2)
    conn = init_db()
    conn.execute(
        "INSERT INTO calls (timestamp, transcript, reply, outcome) VALUES (?,?,?,?)",
        (time.strftime("%Y-%m-%d %H:%M:%S"), transcript, reply, f"ok ({elapsed}s)"),
    )
    conn.commit()
    conn.close()
    return {"transcript": transcript, "reply": reply, "audio": out, "elapsed": elapsed}


if __name__ == "__main__":
    import sys
    wav = sys.argv[1] if len(sys.argv) > 1 else "mic_test.wav"
    result = run_once(wav)
    print(json.dumps(result, indent=2))
