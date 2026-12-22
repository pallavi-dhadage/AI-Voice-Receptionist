"""AI Voice Receptionist: Plivo + Silero VAD + Whisper STT + Groq gpt-oss-20b + Piper TTS."""

import json
import os
import sqlite3
import time

from loguru import logger
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.whisper.stt import WhisperSTTService

from plivo_agent import Agent

with open("business.json") as f:
    biz = json.load(f)

PROMPT = f"""You answer the phone for {biz['name']}.
Hours: {biz['hours']}
Address: {biz['address']}
Services: {', '.join(biz['services'])}
Pricing: {biz['pricing']}
FAQs: {json.dumps(biz['faqs'])}

Answer only from these facts. If unsure, say you'll take a message.
To book a trial class: ask for the caller's name, then the day, then morning or evening.
When you have all three, call book_trial. After it succeeds, tell them it is booked and say goodbye."""

DB_PATH = "calls.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            call_id TEXT,
            intent TEXT,
            outcome TEXT
        )"""
    )
    conn.commit()
    return conn


async def book_trial(params: FunctionCallParams, name: str, day: str, time_slot: str) -> None:
    """Book a free trial class.

    Args:
        name: The caller's name.
        day: The day of the class, such as "Thursday".
        time_slot: Either "7 AM" or "6 PM".
    """
    logger.info(f"Trial booked: {name}, {day} at {time_slot}")
    conn = init_db()
    conn.execute(
        "INSERT INTO calls (timestamp, call_id, intent, outcome) VALUES (?,?,?,?)",
        (
            time.strftime("%Y-%m-%d %H:%M:%S"),
            getattr(params, "call_id", "unknown"),
            "booking",
            f"{name} {day} {time_slot}",
        ),
    )
    conn.commit()
    conn.close()
    await params.result_callback({"booked": True})


agent = Agent(
    direction="inbound",
    public_url=os.environ["PUBLIC_URL"],
    prompt=PROMPT,
    tools=[book_trial],
    stt=lambda: WhisperSTTService(
        settings=WhisperSTTService.Settings(
            model="base.en",
        ),
    ),
    llm=lambda: GroqLLMService(
        api_key=os.environ["GROQ_API_KEY"],
        settings=GroqLLMService.Settings(
            model="openai/gpt-oss-20b",
            reasoning_effort="low",
        ),
    ),
    tts=lambda: PiperTTSService(
        settings=PiperTTSService.Settings(
            voice="en_US-lessac-medium",
        ),
    ),
)

if __name__ == "__main__":
    agent.run()
