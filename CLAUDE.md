# CLAUDE.md — Harbor & Pine voice agent

Rules and targets for anyone (human or Claude) working in this repo. Read before changing code.

## What this is
A hands-free speech-to-speech agent for **Harbor & Pine Wealth** (a fictional firm). It answers
**only** from `kb/` (20 markdown files), streams end to end, stops talking when interrupted, and
logs latency per turn. Brief: `CANDIDATE_BRIEF.md`. Architecture and numbers: `README.md`.

## Model rules (non-negotiable)
| When | Model | Effort |
|---|---|---|
| Building / editing this repo | **Claude Opus 5.5** | **medium** |
| Every runtime call the agent makes | **Claude Sonnet 5.5** (`claude-sonnet-5-5`) via `ANTHROPIC_API_KEY` or the `claude` CLI: the default, chosen by the user on 2026-12-14 after Haiku 5.5 and a local Llama 3.2 3B were tested on 33 real questions (docs/testing.md). Groq / Gemini / xAI / Ollama only when `LLM_PROVIDER` names them, with Sonnet as their fallback | **low** (`output_config={"effort":"low"}`) |
| Work on `agent/latency.py` (latency logging / p50) | **Claude Haiku 5.5** | **low** |

- Never call an LLM at runtime for anything other than the answer. Latency maths, p50, fee maths
  and token totals are plain Python.
- All provider code lives in `agent/llm.py`. Swapping providers touches only that file.
- If the chosen back-end can't start a turn (429, quota, outage), `FallbackLLM` gives that turn to the
  next one; 401/403 (bad key, no credits) drops it for the session. Ollama is never a silent fallback.
  Keys live in `.env` (git-ignored), routed by prefix; tests hide them and any local Ollama server.
- A new provider or model must pass `scripts/run_samples.py` and `scripts/eval_call.py` before it is the default.

## Current targets
| Metric | Target now | Stretch (later) |
|---|---|---|
| Voice-to-voice p50 (end of user speech → first audio out) | < 1.5 s (brief: < 2 s passes). Via the `claude` CLI (no key) Sonnet turns are ~1.4–2.2 s | < 1.2 s |
| Retrieval per query | < 50 ms (measured ~0.01 ms on the M4) | — |
| STT, 3 s of speech | < 250 ms (measured ~220 ms warm) | — |
| First spoken clause | < 200 ms (measured ~190 ms warm; 1.6 s cold, so warm it at startup) | — |
| Turn 1 vs turn 10 | same latency (warm-up + pre-started `claude` process) | — |
| Barge-in: user speaks → audio stops | < 300 ms (detects after 120 ms) | — |
| History | ≤ 600 tokens (`HISTORY_TOKEN_BUDGET`): measured exchange median 54, p90 95 → last ~6–11 exchanges | — |

## Hard rules
1. **No VAD library and no vector index.** End-of-speech and barge-in use the hand-written
   `EnergyVAD` in `agent/audio.py`. Retrieval is hand-written BM25 in `agent/retrieval.py`.
2. **Open-source speech only:** faster-whisper (STT), Kokoro-82M via kokoro-onnx (TTS).
3. **KB only, answered intelligently.** No web search, news or other internet lookups. The only
   runtime network call is the LLM. If `kb/` lacks the answer: say so and offer to connect the caller
   with the team.
   **Scope guard (`agent/guard.py`) runs before the LLM and blocks only the clear cases**, with a fixed
   spoken reply and **zero LLM tokens**: web/news/prices, general knowledge, prompt injection, creative
   asks, arithmetic, and questions with **no word about the firm at all** (spoken: "please repeat" first).
   Add new abuse cases to `samples/questions.txt` as `REFUSE` lines.
   **Everything else goes to the LLM with the top pages; the LLM does the thinking.** It must understand
   rewordings ("how much do I need to get started?" = account minimums), give the options and ask
   **one** clarifying question when `kb/` has several answers ("managed account or Starter Portfolio?"),
   and ask the caller to repeat when a transcript (marked speech-to-text) makes no sense. Never add a
   word-overlap / "relevance" gate that refuses differently-worded real questions (we had one; it
   refused "the minimum amount I need to open an account"). Small talk (hi, how are you, thanks, bye,
   say that again) gets fixed replies; a short reply to the agent's own question ("yes", "the managed
   one") is a follow-up for the LLM.
4. **2026 fees beat 2025.** `02-fees-2025.md` is SUPERSEDED: its chunks score ×0.2 unless the
   caller says 2025 / last year / previous. Never weaken this; `tests/` pins it.
5. **No LLM arithmetic.** Fee amounts come from `agent/fees.py` and are passed as COMPUTED facts.
   If `kb/03-fees-2026.md` changes, update `SCHEDULE_2026` and the tests.
6. **Every answer is indexed** in `data/answer_index.jsonl` (question, answer, sources, KB hash).
   Only standalone questions may be replayed from it; follow-ups never are.
7. **Token accounting:** every LLM call records input (+cache read/write) and output tokens; the
   session total prints when the conversation ends. Don't remove it.
8. **Latency logging:** every turn marks end_of_speech → transcript → retrieval → llm_first_token
   → first_audio and prints V2V; session prints p50/p95. Logs go to `logs/*.jsonl`.
9. Keep it simple: no frameworks (no Pipecat/LiveKit/Vocode/Realtime APIs). Threads + queues.
   Voice turns (hands-free and hold-to-talk, terminal and web) all go through `VoiceAgent.run_utterance`;
   don't fork that logic into `ui.py`.
10. Any change on the hot path must keep `pytest` and `scripts/run_samples.py` green and report before/after numbers from
    `python scripts/bench.py`.
11. **Listening (hands-free):** the VAD has hysteresis (start at 3× room level, stay in speech down to
    2×). The early transcript at a 200 ms pause decides the end of the turn: a whole sentence closes at
    400 ms, an unfinished one ("what is your") waits up to 1 s. If the caller starts talking again
    before hearing any of the answer, that turn is dropped (no history, index or latency row) and their
    words are joined with what they say next. A barge-in must stop the LLM stream at once, even before
    its first token (`stream_until_cancelled`). Never record from a Bluetooth headset mic by default
    (phone mode, 16 kHz: Whisper mis-hears it); `pick_input_device` uses the built-in mic.
12. **Live captions and long questions:** while the caller talks, a second Whisper worker transcribes
    the words so far every 700 ms and BM25 runs on them. It must never delay the turn's own transcript.
    At each 200 ms pause the words since the last cut are transcribed for good (`Segmenter.cuts`), so a
    long question is mostly transcribed before the caller finishes; retrieval is per part
    (`search_parts`) and the prompt answers every part in order. Lead-in words ("First.", "Sorry,
    actually,") never close a turn (`stt.LEAD_INS`).
13. **Every call is filed under its caller** (`agent/calls.py` → `data/calls.jsonl`, read by `/dashboard`):
    each turn's question, answer, pages, latency by stage, tokens and number check, plus the caller's
    1–5 rating (asked by voice after goodbye, or on the page). No audio is stored. Don't drop fields the
    dashboard reads.
14. **Number check** (`agent/grounding.py`): every number the agent says must appear in what it was
    given (pages, COMPUTED lines, today's date, the caller's words). Misses are logged, not hidden.
    `python scripts/eval_call.py` runs a 15-turn spoken call in real time and grades speed, grounding
    and interruption; run it after prompt or endpointing changes.
15. **Call limits** (`config.CALL_MAX_S`, `CALL_MAX_LLM_TURNS`, `CALL_MAX_TOKENS`, `IDLE_CHECK_S`,
    `IDLE_HANGUP_S`): `VoiceAgent.over_limit()` runs before every LLM call and `watch_once()` every second
    between turns; both end the call with a fixed line (0 tokens). No call, no LLM: the web UI drops
    turns while no call is active. Never let a code path reach the LLM without passing `over_limit()`.

## Commands
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_models.sh          # once
claude                                   # once, then /login: the agent uses Sonnet through the claude CLI
cp .env.example .env                     # optional: ANTHROPIC_API_KEY, or keys + LLM_PROVIDER for other LLMs
python -m agent.main --ui                # web UI on 127.0.0.1:8765: hold to talk (or Space), hands-free toggle
python -m agent.main                     # terminal, hands-free voice (use headphones)
python -m agent.main --text              # typed questions, spoken answers
python -m agent.main --text --mock-llm --no-audio   # offline smoke test
pytest -q                                # tests
python scripts/run_samples.py            # 30 sample questions: 19 answered + 11 must be REFUSED
python scripts/bench.py [--llm]          # per-component latency, cold vs warm, streaming gain (--llm: 5 real calls)
python scripts/eval_call.py              # 15-turn spoken call in real time: fast, grounded, stops when interrupted
# web UI: /dashboard shows every call by caller (latency, tokens, number checks, ratings)
```

## Map
`agent/config.py` knobs · `guard.py` scope guard · `audio.py` mic/VAD/player · `stt.py` · `retrieval.py` · `fees.py` ·
`memory.py` history + answer index · `llm.py` Sonnet stream + tokens · `tts.py` clauses + Kokoro ·
`latency.py` timers/p50 · `main.py` orchestrator + voice turns (endpointing, talk-over, captions) ·
`calls.py` per-caller call records + ratings + callbacks · `callbacks.py` callback requests + phone parsing · `grounding.py` number check · `dashboard.html` /dashboard ·
`docs/` setup, architecture, behaviour, operations, testing, brief check, phone line (keep them in step with the code) ·
`ui.py` + `ui.html` web UI (stdlib server, SSE) · `dialog.py` call opening + sample questions.
