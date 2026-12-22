# Product Requirements Document (PRD)
## AI Voice Receptionist — Local & Zero-Cost Phone Agent

### 1. Product Overview
An automated AI voice receptionist that answers inbound phone calls to a business number, greets the caller offline, answers business FAQs accurately, and books appointments into a local SQLite database.

### 2. Goals
- Zero AI API cost (local STT/TTS/VAD, Groq free LLM)
- End-to-end turn latency < 2.5s on CPU-only laptop
- Factual answers grounded in local JSON knowledge base
- Book appointments into SQLite (`calls.db`)
- Run locally on Pop!_OS + Cloudflare Tunnel

### 3. Hardware Target
Lenovo ThinkPad E14 Gen 2 (i5-1135G7, 16GB RAM, no GPU, Pop!_OS 24.04)

### 4. Workflow
1. Caller dials Plivo number
2. Plivo webhook -> FastAPI `/answer` returns XML -> `/ws` WebSocket
3. Piper TTS plays greeting offline
4. Silero VAD detects speech boundaries
5. Whisper local STT transcribes
6. Groq `openai/gpt-oss-20b` generates reply using `business.json`
7. Tool call `book_trial` logs to SQLite
8. Call ends gracefully

### 5. Functional Requirements
- FR-1: Answer Plivo inbound call via V3 signed webhook
- FR-2: Stream 8kHz μ-law bidirectional WebSocket audio
- FR-3: Offline Piper TTS
- FR-4: Silero VAD turn detection
- FR-5: Local Whisper STT (`base.en`/`tiny.en`)
- FR-6: Groq `openai/gpt-oss-20b` LLM
- FR-7: Prompt injection from `business.json` (no RAG)
- FR-8: SQLite booking log
- FR-9: Clean hangup

### 6. Out of Scope
- RAG / vector DB
- Multi-tenant routing
- Payment processing
- Barge-in (v2)
