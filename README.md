# Harbor & Pine voice agent

A hands-free voice agent for Harbor & Pine Wealth (a fictional firm). You talk; it answers out loud,
**only** from the 20 pages in `kb/`. It streams end to end, stops when you interrupt, handles
follow-ups like "and for $8M?", and logs latency and tokens for every turn. The pipeline is wired by
hand with threads and queues; no voice-agent framework is used.

Details live in [`docs/`](docs/README.md): setup, architecture, call behaviour, testing, and a walkthrough.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.11–3.13
pip install -r requirements.txt
bash scripts/download_models.sh                         # Kokoro voice + Whisper model
cp .env.example .env                                    # optional: keys for other LLMs, see below
python -m agent.main --ui                               # http://127.0.0.1:8765  (dashboard: /dashboard)
pytest -q                                               # 80+ tests, offline
```

**LLM:** Claude Sonnet 5.5, through a signed-in `claude` CLI or `ANTHROPIC_API_KEY`. Groq, Gemini, xAI
and a local [Ollama](https://ollama.com) model also work if you name one in `LLM_PROVIDER`. A local 3B
model was tested and wasn't accurate enough (below). See [docs/setup.md](docs/setup.md).

## Architecture

```
mic ─► energy VAD ─► Whisper ─► guard ─► BM25 + fee maths ─► LLM (streamed) ─► Kokoro ─► speaker
         │ end of turn: 400 ms pause,        └ off-topic / small talk:              ▲
         │ longer if the sentence sounds       fixed reply, no LLM                  │
         │ unfinished                                                               │
         └──── you talk while it speaks: audio stops, the LLM is cancelled, it listens
```

**Why this shape.** It's a *streaming cascaded* pipeline (speech-to-text → LLM → text-to-speech with
every stage overlapping), which LiveKit's
[Voice agent architecture: STT, LLM, and TTS pipelines explained](https://livekit.com/blog/voice-agent-architecture-stt-llm-tts-pipelines-explained)
describes as the production standard. A speech-to-speech model can be faster, but it gives less
control over each stage, and the brief rules those products out anyway. The control is what this
agent needs:
- answers grounded in the retrieved pages;
- fees computed in code, not by the model;
- a timer on every stage;
- any part swappable on its own.

The article names the same four latency sources the agent logs (transport, speech-to-text, LLM first
token, first audio). It also notes that a VAD alone can't tell a mid-sentence pause from the end of a
turn, which is why the agent also checks whether the early transcript sounds finished.

| Part | Choice | Why |
|---|---|---|
| Turn detection | Hand-written energy VAD | Starts at 3× and stays in speech down to 2× the room's noise level, so soft words don't end your turn. Under 0.1 ms per frame, fully explainable. |
| Speech-to-text | faster-whisper `base.en` | Open source, local; ~220 ms for 3 s of speech on an M4. |
| Retrieval | Hand-written BM25 | 20 short files with exact terms (W-9, RMD). 0.01 ms per query, no model. The 2025 fee page is down-weighted ×0.2. |
| Fees | `agent/fees.py` | Tiered maths in code; the LLM only reads the result. |
| LLM | Claude Sonnet 5.5, effort low | On 33 real call questions it was the only model tested that never invented facts and always used the computed fee. |
| Text-to-speech | Kokoro-82M | Open source, natural voice, ~0.2 s to the first clause. |
| Audio | `sounddevice` | Plays 20 ms blocks with a stop check on each, so a barge-in cuts audio at once. |

Memory: the last exchanges, within 600 tokens. A measured exchange is ~54 tokens, and follow-ups
reach back 1–3 turns.

## Latency (Apple M4)

| Step | Target | Measured |
|---|---|---|
| End of speech → transcript | — | 520 ms live (includes the 400 ms end-of-turn pause) |
| Retrieval | < 50 ms (brief) | 0.01 ms |
| LLM first token | 200–400 ms (LiveKit's target) | 1.0–1.6 s via the `claude` CLI; ~0.5 s via API |
| First token → first audio | 100–300 ms (LiveKit's target) | ~0.2 s |
| Barge-in → audio stops | < 300 ms (brief) | 94–280 ms |
| **Voice-to-voice p50** | **< 2 s passes, < 1.2 s excellent** | **1.61 s** in a scripted test call; **2.2–2.6 s** in live calls |

Every turn prints these steps and writes them to `logs/latency-*.jsonl`. Each session prints p50
and p95; each call is saved per caller and shown on `/dashboard`.

## Choosing the LLM (tested on 33 real call questions)

Every question from recorded calls was replayed in order (so follow-ups keep their context) with the
same prompt, pages and computed fees. Only the model changed.

| Model | First word p50 / p95 | Result |
|---|---|---|
| **Claude Sonnet 5.5** (`claude` CLI) | 0.99 s / 4.2 s | ✅ Right fees, says "I don't have that" when it doesn't, clarifies well. **The default.** |
| Claude Haiku 5.5 (`claude` CLI) | 0.99 s / 3.1 s | ❌ No faster through the CLI; read its own reasoning aloud in 3 answers. |
| Llama 3.2 3B (Ollama, local, free) | 1.0 s / 2.5 s | ❌ Free and fast, but got a fee wrong ($9,000 instead of $16,000), invented answers and asked to repeat clear questions. |

xAI Grok wasn't usable (the account had no credits). Groq and Gemini free tiers are built in but
untested. The speed lever is how the LLM is reached (an API key ~0.5 s), not a smaller model.
Details: [docs/testing.md](docs/testing.md).

## Known weaknesses

- Live voice-to-voice is over 2 s, almost entirely because of the LLM's first token through the CLI.
- Claude is paid, so the brief's "free only" rule isn't met. A free local model (Llama 3.2 3B via Ollama)
  was as fast (1.0 s to the first word), but in the same 33-question test it got a fee wrong, invented
  answers and asked to repeat clear questions. Groq / Gemini free tiers are built in but untested.
- Whisper `base.en` mis-hears some words, especially when you talk over the agent.
- There's no echo cancellation: on laptop speakers you must speak clearly over the agent. Headphones work best.

## Next

1. A faster LLM path (an API key or a fast free tier, tested like the local model was), and starting the
   LLM early at the 200 ms pause.
2. A more accurate speech-to-text model, and WebRTC echo cancellation.
3. A phone line. Twilio Media Streams sends 8 kHz μ-law audio over a WebSocket. Decode it, upsample to
   16 kHz and feed the same pipeline, then send Kokoro's audio back as μ-law, with a `clear` message on
   barge-in. See [docs/phone-line.md](docs/phone-line.md).
