# Work Breakdown Structure (WBS)
## AI Voice Receptionist Build Plan

### Phase 1: Environment & Skeleton [DONE]
- [x] 1.1 Verify Python 3.12.3 & 8.7GB free RAM
- [x] 1.2 Project dir ~/storage/ai-voice-receptionist
- [x] 1.3 Create .venv
- [x] 1.4 Install plivo-voice-agent + pipecat-ai[whisper,groq,piper,silero]

### Phase 2: Assets & Configuration
- [ ] 2.1 Download Piper voice model (en_US-lessac-medium.onnx + .json)
- [ ] 2.2 Create business.json
- [ ] 2.3 Create .env with Plivo & Groq keys
- [ ] 2.4 Create .gitignore

### Phase 3: Core Agent Implementation
- [ ] 3.1 Write receptionist.py
- [ ] 3.2 STT factory: WhisperSTTService(model="base.en")
- [ ] 3.3 LLM factory: GroqLLMService(model="openai/gpt-oss-20b", reasoning_effort="low")
- [ ] 3.4 TTS factory: PiperTTSService(voice="en_US-lessac-medium")
- [ ] 3.5 SQLite init_db() and book_trial()
- [ ] 3.6 Inject business.json into prompt

### Phase 4: Network & Telephony
- [ ] 4.1 cloudflared tunnel --url http://localhost:8000
- [ ] 4.2 Set PUBLIC_URL in .env
- [ ] 4.3 plivo login & create application --answer-url $PUBLIC_URL/answer
- [ ] 4.4 Attach number to application

### Phase 5: Testing
- [ ] 5.1 python -c "import receptionist" smoke test
- [ ] 5.2 python receptionist.py and check port 8000
- [ ] 5.3 Live call test (<2.5s latency)
- [ ] 5.4 Test booking -> sqlite3 calls.db
- [ ] 5.5 Verify 403 on unsigned /answer

### Phase 6: GitHub
- [ ] 6.1 Write README.md
- [ ] 6.2 git init, commit (exclude .env, models/, .venv/)
- [ ] 6.3 git push
