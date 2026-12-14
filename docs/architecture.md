# Architecture

One Python process, threads and queues, no voice framework. The only network call is the LLM.
Everything else (speech-to-text, search, fee maths, text-to-speech) runs on the machine.

```
mic (16 kHz, 20 ms frames)
  └─ Segmenter: energy VAD, end of turn, pause chunks, barge-in            agent/audio.py
       ├─ every 700 ms of speech: live caption ─ Whisper worker 2 ─ BM25 prefetch
       └─ at each 200 ms pause: words since the last pause ─ Whisper worker 1 ─┐   agent/stt.py
                                                                               ▼
 VoiceAgent.run_utterance → handle()                                         agent/main.py
   kept talking? · follow-up? · small talk / rating · scope guard · call limits   → fixed reply, 0 tokens
   saved answer? → BM25 per part of the question → fee maths → prompt        retrieval.py · fees.py
   → Claude Sonnet 5.5 (effort low), streamed; a barge-in stops it at once   llm.py
   → clause splitter → Kokoro-82M → speaker (20 ms blocks, stop flag)        tts.py · audio.py
   after the turn: number check · latency · tokens · call record · history   grounding.py · latency.py · calls.py · memory.py
 web page and /dashboard: stdlib HTTP server + Server-Sent Events            ui.py · ui.html · dashboard.html
 watchdog, every second between turns: silence and call-length limits       main.py (watch_once)
```

## 1. Listening: `agent/audio.py`

- **MicStream** reads the microphone in 20 ms frames at 16 kHz. `pick_input_device` prefers the
  built-in mic: Bluetooth headset mics switch to 16 kHz "phone mode", which Whisper mis-hears.
- **EnergyVAD** compares each frame's RMS with a running room-noise floor. **Hysteresis:** a word must
  be 3× the room level to *start* an utterance, but only 2× to *continue* one, so soft syllables at the
  end of a sentence don't cut the caller off.
- **End of turn.** 200 ms into a pause, the words so far are transcribed. If they sound finished
  ("What's the fee?") the turn ends at 400 ms of silence; if not ("what is your", "First.", "Sorry,
  actually,") it waits up to 1 s.
- **Long questions.** Words before each pause (at least 2 s of speech) become a final chunk, so a
  15-second, three-part question is mostly transcribed while the caller is still talking. At the end
  only the last piece is left.
- **Barge-in.** While the agent talks, the mic level is compared with the predicted echo of what the
  speaker is playing (learned per answer, a percentile of recent mic/speaker ratios so it can't creep
  up). 6 voiced frames out of the last 8 stop the audio and the agent listens.
- **Hold-to-talk** (web page) records while the button or Space is held, instead of using the VAD.

## 2. Speech-to-text: `agent/stt.py`

faster-whisper `base.en`, int8 on CPU, with **two workers**:

- worker 1: the turn's own transcripts (one per pause chunk, and the last piece at the end);
- worker 2: live captions every 700 ms, so a caption never delays the answer.

Output length is capped by audio length, and filters drop Whisper's typical hallucinations
(no-speech segments, repeated loops). `sounds_finished()` judges whether a transcript ends mid-sentence.

## 3. Deciding what to do: `handle()` in `agent/main.py`

Cheapest checks first; most turns that don't need the LLM never reach it.

1. **You kept talking.** If the caller speaks again before hearing any of the answer, that turn is
   dropped (no history, no log) and the words are joined with what they say next.
2. **Follow-up.** "and for $8M?" or "the Starter one" is joined with the previous question
   (`memory.is_followup`).
3. **Fixed replies, 0 tokens:** small talk (hi, how are you, thanks, say that again), the end-of-call
   rating, the **scope guard** (`agent/guard.py`: web, news, prices, prompt injection, creative asks,
   arithmetic, or no word about the firm at all) and the **call limits** (`over_limit()`).
4. **Saved answer.** A repeated standalone question is replayed from `data/answer_index.jsonl`.

## 4. Finding the answer

- **Retrieval** (`agent/retrieval.py`): hand-written BM25 over the 20 pages in `kb/`, about 0.01 ms.
  Light stemming and spoken-word synonyms ("insured" → FDIC, "get started" → minimums). The 2025 fee
  page is marked SUPERSEDED and scores ×0.2 unless the caller asks about 2025. `search_parts` gives
  each part of a multi-part question its own best page (top 3 + one per part, at most 5).
- **Fee maths** (`agent/fees.py`): any dollar amount is run through the tiered 2026 schedule
  (or 2025 if asked). The exact figure goes into the prompt as a COMPUTED line; the LLM never
  does arithmetic.

## 5. The LLM: `agent/llm.py`

- **Prompt:** the pages found, the COMPUTED fee lines, today's date, the question (marked
  "speech-to-text, may be mis-heard" when spoken), and the last exchanges within a 600-token budget.
- **Rules (system prompt):** answer only from the pages; understand rewordings; when the pages hold
  several answers, give the options and ask one clarifying question; ask the caller to repeat a
  garbled transcript; if the pages don't cover it, say so and offer the team; answer every part of a
  multi-part question in order; 1–3 short spoken sentences, opening with a short phrase.
- **Model:** Claude Sonnet 5.5 at effort low by default (`ANTHROPIC_API_KEY`, or a signed-in `claude`
  CLI with two processes kept warm). Groq, Gemini, xAI and local Ollama are built in and chosen with
  `LLM_PROVIDER` (plain HTTPS streaming, kept-alive connections, no SDK; the model is picked at
  start-up from what the key can use), with Sonnet as their fallback. Offline canned answers with `--mock-llm`.
- **Streaming:** text streams into the speech pipeline as it arrives. `stream_until_cancelled`
  stops the stream within 20 ms of a barge-in, even before the first token.

## 6. Speaking: `agent/tts.py` and `agent/audio.py`

- **ClauseSplitter** cuts the stream at `. ! ? ; :` or a comma; the first clause may be short
  ("For a managed account,") so the voice starts about 0.2 s after the first token. Numbers like
  "$52,000" and "3.10%" are never split.
- **Kokoro-82M** (kokoro-onnx, int8) voices each clause, about 9× faster than real time on an M4.
  Fixed lines (greeting, refusals, rating question) are synthesized at startup and cached.
- **Player** plays 20 ms blocks and checks a stop flag on every block, so a barge-in silences it at once.

## 7. After each turn

- `agent/grounding.py` checks every number the agent said against what it was given (pages, COMPUTED
  lines, date, the caller's words). Misses are logged, never hidden.
- `agent/latency.py` records end of speech → transcript → retrieval → first token → first audio.
- `agent/calls.py` appends the turn to the caller's call record; `/dashboard` reads it.
- `agent/memory.py` keeps the history (≤ 600 tokens) and the answer index.
- The terminal prints a trace of every step (see [operations.md](operations.md)).

## 8. Threads

| Thread | Does |
|---|---|
| mic callback | feeds frames to the Segmenter (VAD, endpointing, barge-in) |
| STT pool (1) and caption pool (1) | Whisper workers: turn transcripts and live captions |
| job worker | runs one turn at a time, in order, so the agent never talks over itself |
| LLM stream | reads the model's stream; cancellable |
| TTS worker | clause → audio |
| player callback | speaker output, stop flag every 20 ms |
| watchdog | silence and call-length limits, every second |
| HTTP server | web page, `/events` (SSE), `/api/*`, `/dashboard` |

## Where the time goes

Typical answer, last word spoken → first word heard: **about 1.6–2.0 s** on an Apple M4 with the
`claude` CLI.

| Stage | Time |
|---|---|
| End-of-turn pause + final transcript | ~0.45–0.5 s |
| Retrieval | ~0.01 ms |
| LLM first token (CLI) | ~1.0–1.7 s; with an API key ~0.5 s |
| First audio | ~0.2 s |

## Files

| File | Role |
|---|---|
| `agent/main.py` | `VoiceAgent`: turns, endpointing, talk-over, captions, call start/end, limits, CLI entry point |
| `agent/audio.py` | mic, EnergyVAD, Segmenter, Player |
| `agent/stt.py` | faster-whisper, hallucination filters, `sounds_finished` |
| `agent/guard.py` | scope guard and small-talk replies |
| `agent/retrieval.py` | BM25, stemming, synonyms, `search_parts` |
| `agent/fees.py` | tiered fee calculator → COMPUTED facts |
| `agent/llm.py` | system prompt, API / CLI / mock back-ends, token meter |
| `agent/tts.py` | clause splitter, Kokoro, audio cache |
| `agent/memory.py` | history within the token budget, answer index |
| `agent/latency.py` | per-turn timers, p50/p95 |
| `agent/calls.py` | per-caller call records and ratings |
| `agent/grounding.py` | number check, spoken-rating parser |
| `agent/dialog.py` | opening line, rating and limit lines, sample questions |
| `agent/config.py` | every tunable value |
| `agent/ui.py`, `ui.html`, `dashboard.html` | web page and dashboard |
| `kb/` | the 20 knowledge-base pages: the only source of answers |
