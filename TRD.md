# Technical Requirements Document (TRD)
## AI Voice Receptionist Architecture & Implementation Spec

### 1. Architecture Overview
Pipecat 1.19 + plivo-voice-agent pipeline:
Plivo PSTN -> /answer XML -> /ws WebSocket (8kHz μ-law)
-> Silero VAD -> Whisper STT (CPU) -> Groq gpt-oss-20b
-> business.json prompt -> Piper TTS (CPU) -> Plivo Audio Out
-> SQLite calls.db

### 2. Stack
- Telephony: Plivo + plivo-voice-agent
- Tunnel: Cloudflare Tunnel / ngrok
- VAD: Silero VAD (pipecat-ai[silero])
- STT: Whisper local (pipecat-ai[whisper]) — model base.en/tiny.en
- LLM: Groq openai/gpt-oss-20b (pipecat-ai[groq]), reasoning_effort=low
- TTS: Piper TTS en_US-lessac-medium (pipecat-ai[piper])
- Knowledge: business.json (prompt injection)
- DB: SQLite calls.db
- Security: Plivo V3 HMAC signature verification

### 3. Audio Spec
- Inbound: 8kHz μ-law base64 JSON via /ws
- Pipecat PlivoFrameSerializer handles 8kHz μ-law <-> 16kHz PCM
- Piper resampled to 8kHz μ-law for output

### 4. Environment Variables
PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN, GROQ_API_KEY, PUBLIC_URL

### 5. Hardware Constraints
i5-1135G7, 16GB RAM, 8.7GB free, no CUDA GPU. CPU-only Whisper base.en + Piper; LLM offloaded to Groq API.

### 6. Failure Modes
- 403 on /answer -> PUBLIC_URL mismatch
- Silent call -> invalid GROQ_API_KEY or missing Piper model
- Missing module -> ensure pipecat-ai[whisper,groq,piper,silero]
