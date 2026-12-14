# Lumida on-site assessment: a fast speech-to-speech agent with retrieval

**Time:** 2 hours, building and measuring. The demo and walkthrough come after.
**Tools:** a MacBook, Claude, and free tools only.

## The task

Build a voice agent for **Harbor & Pine Wealth**, a fictional wealth firm. A person talks to it out loud, and it answers out loud from the firm's knowledge base in `kb/`, which has 20 short markdown files.

The bar is a real conversation: it should feel fast, it should never make things up, and it should stop talking when you interrupt it.

## Rules

1. **Free only.** Use open-source models and libraries, or free API tiers that don't need a credit card. No paid APIs and no trial credits that need a card.
2. **Wire the pipeline yourself.** You may use libraries for single parts, for example a speech-to-text model, a VAD, a TTS model or a vector index. You may not use an end-to-end voice-agent product or framework. That rules out OpenAI Realtime, Gemini Live, Vapi, Retell, ElevenLabs Agents, Pipecat, LiveKit Agents and Vocode. The orchestration between the parts is yours to write.
3. **Use Claude as much as you like.** You will be asked to explain any line of code and any choice you made, without Claude open.
4. **Answer only from `kb/`.** If the answer isn't in the knowledge base, the agent says it doesn't know and offers to connect the caller with the team.

## Must have

| # | Requirement | What "done" looks like |
|---|---|---|
| 1 | **Hands-free turns** | Mic in, speaker out, with no push-to-talk. A VAD decides when the user has finished speaking. A browser page or a terminal app are both fine. |
| 2 | **Streaming end to end** | LLM tokens stream. TTS starts speaking on the first sentence or clause, not after the full reply is written. |
| 3 | **Retrieval** | The `kb/` files are chunked and indexed. Every answer uses the retrieved text and can name its source file. The superseded 2025 fee schedule must not beat the current 2026 one. |
| 4 | **Barge-in** | If the user starts talking while the agent is speaking, audio stops within about 300 ms and the agent listens. |
| 5 | **Conversation memory** | Follow-ups work, for example "and for $8M?" after a fee question. History is kept inside a token budget you choose and can justify. |
| 6 | **Latency logging** | Every turn logs timestamps for each step: end of user speech → final transcript → retrieval done → LLM first token (TTFT) → first audio byte played. Print the **voice-to-voice latency** (end of user speech to first audio out) for each turn, and the p50 over the session. |
| 7 | **README** | An architecture sketch (ASCII is fine), each component with why you picked it, a latency budget table (target vs measured for each step), known weaknesses, and what you'd do next. |

## Targets

- **Voice-to-voice latency, p50:** under 1.2 s is excellent, under 2 s passes, over 3 s fails.
- **Retrieval:** under 50 ms per query.

## Stretch goals, if you have time

- Start retrieval on partial transcripts before the user has finished.
- Deterministic arithmetic: the fee questions need maths, so don't trust the LLM to do it.
- Warm-up and caching so the first turn is as fast as the tenth.
- One paragraph on how you'd put this on a phone line: Twilio Media Streams, 8 kHz μ-law audio and WebSockets.

## Hand in at 2:00

1. The repo, running on this MacBook.
2. A live demo: we ask about 10 spoken questions, including interruptions and follow-ups.
3. The latency log from the demo.
4. A 20-minute walkthrough of the architecture and code.

## Free components you might consider (none required)

- **Speech-to-text:** faster-whisper, whisper.cpp, Moonshine, Vosk, or the Groq free tier (Whisper)
- **LLM:** the Groq free tier, the Gemini free tier, or Ollama running locally
- **Text-to-speech:** Kokoro-82M, Piper, or the browser's speechSynthesis
- **VAD:** Silero VAD or webrtcvad
- **Retrieval:** sentence-transformers (bge-small or MiniLM), FAISS, Chroma, sqlite-vec, or BM25 (rank_bm25)
- **Transport:** FastAPI with WebSockets, or sounddevice or PyAudio for a terminal app
