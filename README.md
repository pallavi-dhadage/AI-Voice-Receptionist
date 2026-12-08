```markdown
# 🎙️ AI Voice Receptionist

A zero-cost, open-stack voice agent that answers questions, holds a conversation,
and speaks back — built to demonstrate a production-grade voice AI pipeline.

> Hold the button, speak, hear the answer. Under 600 lines. No paid services.

---

## ✨ Features

- 🎤 **Push-to-talk** — hold to record, release to send (mouse + touch)
- 🗣️ **Live conversation** — STT → LLM → TTS in one linear pipeline
- 🧠 **Context-aware** — remembers the last 10 turns for follow-up questions
- 💬 **Visible transcripts** — chat bubbles for both user and assistant
- ⚡ **Low latency** — ~1.5s end-to-end using Groq's LPU inference
- 🆓 **100% free stack** — no credit card, no API key for TTS
- 🛟 **Graceful failures** — every error speaks a recovery message

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Browser
        Mic["🎤 Mic"] --> Rec["MediaRecorder"]
        Play["🔊 Playback"]
    end
    subgraph Backend["FastAPI"]
        WS["WebSocket"]
        STT["STT<br/>Groq Whisper"]
        LLM["LLM<br/>Llama 3.3 70B"]
        TTS["TTS<br/>edge-tts"]
    end
    Rec -->|audio blob| WS --> STT --> LLM --> TTS --> WS -->|MP3| Play
```

**One linear pipeline. No database, no queue, no orchestration layer.**

---

## 🧰 Tech Stack

| Layer | Choice | Why |
|---|---|---|
| **Frontend** | Vanilla HTML/CSS/JS + `MediaRecorder` | No build step, instant demo |
| **Backend** | FastAPI + WebSocket | Native async, handles audio streams |
| **STT** | Groq `whisper-large-v3-turbo` | Free tier, fastest inference |
| **LLM** | Groq `llama-3.3-70b-versatile` | Free, 70B quality, sub-second |
| **TTS** | `edge-tts` | **No API key**, natural neural voices |
| **Fallback LLM** | OpenRouter `:free` models | Handles Groq rate limits |

---

## 🚀 Quick Start

### 1. Clone and install

```bash
git clone https://github.com/yourname/voice-receptionist.git
cd voice-receptionist
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get a free Groq API key

1. Sign up at [console.groq.com](https://console.groq.com) (no credit card)
2. Create an API key

### 3. Configure

```bash
cp .env.example .env
# Edit .env and paste your GROQ_API_KEY
```

### 4. Run

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000** → hold the button → speak → hear the reply.

---

## 📁 Project Structure

```
voice-receptionist/
├── app/
│   ├── main.py             # FastAPI app + WebSocket handler
│   ├── config.py           # Env loading + Settings
│   ├── prompts.py          # Receptionist system prompt
│   └── services/
│       ├── stt.py          # Groq Whisper transcription
│       ├── llm.py          # LLM reply (Groq / OpenRouter)
│       └── tts.py          # edge-tts synthesis
├── static/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚙️ Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | ✅ | — | Free key from console.groq.com |
| `LLM_PROVIDER` | ❌ | `groq` | `groq` or `openrouter` |
| `LLM_MODEL` | ❌ | `llama-3.3-70b-versatile` | Any Groq/OpenRouter model |
| `OPENROUTER_API_KEY` | ❌ | — | Only if `LLM_PROVIDER=openrouter` |
| `TTS_VOICE` | ❌ | `en-US-AriaNeural` | Any edge-tts voice |
| `BUSINESS_NAME` | ❌ | `Acme Corp` | Used in the system prompt |

---

## 🔌 WebSocket Message Contract

**Client → Server:** one binary frame containing a complete audio utterance.

**Server → Client:** JSON text frames in order.

```json
{"type":"status", "stage":"transcribing|thinking|speaking"}
{"type":"transcript", "role":"user|assistant", "text":"..."}
{"type":"audio", "format":"mp3", "data":"<base64>"}
{"type":"error", "message":"..."}
```

---

## ⏱️ Latency Budget

| Stage | Target | Actual |
|---|---|---|
| Record + upload | ~200ms | ~200ms |
| STT (Groq) | <500ms | ~300ms |
| LLM first token | <800ms | ~400ms |
| TTS synthesis | <800ms | ~600ms |
| **Total** | **<3s** | **~1.5s** ✅ |

---

## 🧪 Tested On

- Chrome / Edge (WebM/Opus)
- Safari (MP4/AAC fallback)
- Python 3.11+

---

## 🗺️ Roadmap

- [ ] **Streaming TTS** — play first chunk while rest synthesizes (~600ms saved)
- [ ] **Barge-in** — interrupt the AI mid-reply
- [ ] **Local fallback** — `faster-whisper` + Ollama for zero-network mode
- [ ] **Post-call pipeline** — Twilio webhook → batch transcription → calendar booking
- [ ] **RAG** — only when knowledge base exceeds ~50KB or becomes multi-tenant

---

## 💡 Design Decisions

- **Why Groq?** The LLM is the latency bottleneck (~800ms of the budget). Groq's LPU inference cuts first-token time dramatically.
- **Why edge-tts?** Zero cost, no API key, natural voices. Documented swap path to Cartesia/ElevenLabs for production.
- **Why no database?** The live call is ephemeral; in-memory state is faster. Persistence belongs to the post-call pipeline.
- **Why no RAG?** A small-business knowledge base (~3KB) fits in the system prompt. Prompt stuffing is faster *and* more reliable than retrieval at this scale.

---

## 📄 License

MIT — use it, fork it, ship it.
```

