# Walkthrough and study guide

Everything needed to present this project and answer questions about any line or choice without
notes. Read it top to bottom once; use the cheat sheet and the Q&A before the walkthrough.
Line numbers refer to the `main` branch at the time of writing (`file.py:line`).

- [1. The 60-second pitch](#1-the-60-second-pitch)
- [2. A 20-minute walkthrough script](#2-a-20-minute-walkthrough-script)
- [3. One question, traced through the code](#3-one-question-traced-through-the-code)
- [4. Every component in depth](#4-every-component-in-depth)
- [5. Choices and their alternatives](#5-choices-and-their-alternatives)
- [6. Numbers to know](#6-numbers-to-know)
- [7. Likely questions, with answers](#7-likely-questions-with-answers)
- [8. Weaknesses to state before they're found](#8-weaknesses-to-state-before-theyre-found)
- [9. Live demo script](#9-live-demo-script)

---

## 1. The 60-second pitch

> It's a hands-free voice agent for a fictional wealth firm. You talk; it answers out loud, only from
> the 20 markdown pages in `kb/`. The whole pipeline is wired by hand with threads and queues: an
> energy VAD I wrote decides when you've finished, faster-whisper transcribes, a BM25 index I wrote
> finds the pages, a small calculator does all fee maths, Claude Sonnet writes a one-to-three
> sentence answer that streams into Kokoro text-to-speech clause by clause, and the speaker stops
> within about 300 ms if you talk over it. Every turn logs five timestamps and the voice-to-voice
> latency; every call is filed per caller with tokens and a rating, and there's a dashboard.
> Live it runs about 1.6–2.6 s voice-to-voice; nearly all of that is the LLM's first token through
> the `claude` command. It never invents numbers: every number it speaks is checked against what it was given.

---

## 2. A 20-minute walkthrough script

| Min | Show | Say |
|---|---|---|
| 0–2 | README architecture sketch | The pitch above. The bar: fast, never makes things up, stops when interrupted. |
| 2–5 | `agent/audio.py`: `EnergyVAD`, `Segmenter.feed` | How a turn starts and ends: RMS vs room noise, hysteresis 3×/2×, 400 ms hangover, the early transcript at 200 ms deciding "finished or not", pause chunks for long questions. |
| 5–7 | `agent/main.py`: `run_utterance`, `speech_started` | Talking again before hearing the answer drops it and joins the words; echo filter; transcripts from chunks. |
| 7–10 | `handle()` (`main.py:311`) | The order of checks: follow-up, small talk, guard, call limits, saved answer, retrieval, fee maths, LLM. Cheapest first; 0 tokens for anything that doesn't need the model. |
| 10–12 | `agent/retrieval.py` | One chunk per file, BM25 by hand, synonyms for spoken words, 2025 fees ×0.2, `search_parts` for multi-part questions. |
| 12–13 | `agent/fees.py` | Tiered schedule; the LLM reads a COMPUTED line and never does arithmetic. |
| 13–15 | `agent/llm.py` | System prompt rules, the three back-ends, streaming, cancelling within 20 ms even before the first token. |
| 15–16 | `agent/tts.py` | Clause splitter (short first clause), Kokoro, why streaming saves ~1.2 s. |
| 16–17 | Barge-in in `Segmenter.feed` + `Player` | Predicted echo, 6 of 8 frames, stop flag per 20 ms block. |
| 17–19 | Terminal trace + `/dashboard` | Latency per step, p50, tokens, number check, per-caller records, limits. |
| 19–20 | `docs/requirements.md` | Honest status: met / not met, and what I'd do next. |

---

## 3. One question, traced through the code

Caller (hands-free): *"What's the advisory fee on two million?"* then *"And for eight million?"*

1. **Mic → frames.** `MicStream._cb` (`audio.py:210`) pushes 20 ms frames (320 samples at 16 kHz) to
   `Segmenter.feed` (`audio.py:87`).
2. **Start of speech.** `EnergyVAD.is_speech` (`audio.py:29`): RMS > max(noise × 3, 0.012). Three
   voiced frames in a row (60 ms) open an utterance; 200 ms of pre-roll is kept so the first syllable
   isn't lost. `on_speech_start` → `VoiceAgent.speech_started` (`main.py:497`).
3. **While talking.** Every 700 ms `on_partial` → `VoiceAgent.caption` (`main.py:553`) on the second
   Whisper worker → `prefetch` (`main.py:570`) runs `search_parts` on the words so far and shows a
   live caption with the pages found.
4. **Pause.** After 200 ms of silence `on_pause` → `_on_pause` (`main.py:509`) transcribes the words
   since the last cut on worker 1 and calls `set_verdict` with `sounds_finished(text)`
   (`stt.py:59`). Finished sentence → the turn closes at 400 ms; unfinished ("what is your", "First.")
   → up to 1,000 ms.
5. **End of speech.** `on_utterance` → `_utterance_done` (`main.py:534`) builds the list of chunks
   (finished transcripts are reused) and queues the job. `t_eos` = the last voiced frame: the honest
   start of the voice-to-voice clock.
6. **Transcript.** `run_utterance` (`main.py:603`) joins chunk texts, drops it if it's our own echo
   (`is_echo`, `main.py:297`), joins any carried words, then calls `handle(spoken=True)`.
7. **`handle()`** (`main.py:311`):
   - `is_followup` (`memory.py:70`): no history yet → false.
   - `guard.small_talk` → none; `guard.check` (`guard.py:99`) → has firm words ("advisory", "fee") → pass.
   - `over_limit()` (`main.py:181`) → none.
   - `index.lookup` (`memory.py:109`): no saved answer with the same amounts.
   - `retriever.search_parts` → `03-fees-2026.md` top (the 2025 page is ×0.2).
   - `parse_amounts` → [2,000,000]; `fee_fact` (`fees.py:56`) → "COMPUTED … $9,000 + $7,000 = $16,000
     per year, $4,000 per quarter, effective 0.80%".
   - `build_user_message` (`llm.py:69`): pages + COMPUTED + today's date + "Caller (speech-to-text,
     may be mis-heard): …"; history = none.
   - `stream_until_cancelled` (`llm.py:76`) iterates the model's text deltas; first delta marks
     `llm_first_token`; each delta goes into `ClauseSplitter.push` (`tts.py:22`); every complete
     clause is queued to the TTS worker.
8. **Speech.** `_tts_worker` (`main.py:132`) → `TTS.synth` (Kokoro) → `Player.play`. The player
   callback fires `first_audio` on the first non-silent block → V2V is printed.
9. **After.** Number check (`grounding.unsupported`), latency row, call-record row, history add,
   answer-index add, `[done]` line in the terminal, `done` event to the page.
10. **"And for eight million?"** `FOLLOWUP_START` matches "and" → follow-up → the retrieval query
    becomes previous question + this one → fee page again; `parse_amounts` on "8 million" →
    $52,000 / $13,000; history carries the first exchange so the model knows it's the same topic.

---

## 4. Every component in depth

### 4.1 Listening: `agent/audio.py` (296 lines)

- **`EnergyVAD`** (`:22`). `rms(frame)`; `is_speech(frame, ratio, floor, adapt)` is
  `r > max(noise × ratio, VAD_MIN_RMS, floor)`. The noise floor follows non-speech frames
  (`0.95·old + 0.05·new`) and is frozen while the caller talks, so speech can't raise it.
  The brief allowed Silero or webrtcvad; the project rule was "no VAD library". Energy VAD is
  <0.1 ms per frame, has no model, and is fully explainable; its weakness is loud non-speech noise.
- **Hysteresis.** `VAD_START_RATIO 3.0` to start, `VAD_CONTINUE_RATIO 2.0` to stay in speech: soft
  word endings don't end the turn. MacBook room level measured ~0.010 RMS.
- **`Segmenter.feed`** (`:87`) is a small state machine per frame:
  - not in speech: collect pre-roll; count voiced frames; open the utterance at 3 (or the barge-in rule);
  - in speech: append; on voice, reset silence, commit a pending cut (long questions), fire partial
    captions every 700 ms; on silence, at 200 ms call `on_pause`, then close after the hangover
    (400 ms, or 1,000 ms if the verdict says "unfinished").
- **Pause chunks** (`cuts`): words before a pause become final if ≥ 2 s of speech came before it
  (`CHUNK_MIN_MS`), so only the tail is transcribed at the end of a long question.
- **Barge-in** (the `if speaking:` branch). Predicted echo = `echo_gain × speaker level`, where the
  speaker level is the loudest output block in the last 160 ms (`Player.level`). `echo_gain` is
  learned in the first 200 ms of each answer (no barge-in during those 10 frames), then tracked as the
  **75th percentile** of agent-only mic/speaker ratios over the last 1 s. A percentile can't creep up
  when the caller murmurs (the old running mean did). Mic level = 2nd-loudest frame in 160 ms (a
  single click can't count). Voiced = mic > 1.5 × predicted echo. **6 of the last 8 frames** voiced
  → `on_barge_in`.
- **`pick_input_device`** (`:172`): avoids Bluetooth headset mics (16 kHz phone mode wrecks Whisper).
- **`Player`** (`:223`): sounddevice output callback, 20 ms blocks, a queue of chunks; `stop()`
  clears it so the next callback plays silence. `level()` feeds the echo model.

### 4.2 Speech-to-text: `agent/stt.py` (101 lines)

- faster-whisper `base.en`, int8, CPU, `num_workers=2`, `beam_size=1`, `temperature=0` (the default
  fallback re-decodes up to 5 times: it once caused 10 s turns), no timestamps, a one-line domain
  prompt. ~220 ms for 3 s of speech on an M4.
- `max_tokens(seconds)` (`:27`) caps output by audio length (stops runaway hallucinations, never truncates a 25 s question).
- `clean()` (`:31`) drops segments Whisper itself marks as no-speech or low-confidence and collapses loops.
- `sounds_finished()` (`:59`): ends in `.?!` and the last word isn't a dangling word ("the", "for",
  "what") or a lead-in ("first", "actually", "sorry") unless it's a question.
- Two workers so live captions (worker 2) never delay the turn's own transcript (worker 1).

### 4.3 Turn orchestration: `agent/main.py` (726 lines)

- **`speech_started`** (`:497`): if the current turn's answer isn't audible yet, mark it superseded and
  set its cancel event. `handle` then drops it (no history, no latency row) and `carry` joins its
  words with the next utterance.
- **`run_utterance`** (`:603`): one entry point for hands-free and hold-to-talk, terminal and web.
- **`handle`** (`:311`): the order matters: cheap deterministic checks first, the LLM last.
  `follow = follow and not blocked` so "bye" isn't tagged a follow-up.
- **`say`** (`:144`): fixed lines (opening, limits) are interruptible like answers.
- **`barge_in`** (`:117`): set cancel (stops LLM and pending TTS), `player.stop()`, drain the TTS queue.
- **Warm-up** `_warm` (`:100`): BM25, Kokoro first call (1.6 s cold → 0.2 s), fixed lines pre-synthesized,
  both Whisper workers, `claude` processes already spawned.
- **Call lifecycle**: `start_call` (`:163`), `end_call` (`:239`), `rate` (`:292`), `hang_up` (`:230`).
- **Limits**: `over_limit` (`:181`) before every LLM call; `watch_once` (`:197`) every second between
  turns (silence nudge at 30 s, hang-up at 60 s, "a minute left", 10-minute cap).

### 4.4 Scope guard: `agent/guard.py` (113 lines)

`check()` (`:99`) in order: over 400 chars → too long; `DENY` regex (web, news, prices, weather,
sports, stock tips, prompt injection, "pretend", poems, arithmetic) → out of scope; a follow-up →
pass; no content words → no question; any word from the KB vocabulary → pass (the LLM decides);
one unknown word → "didn't catch that"; otherwise not in the KB. Spoken turns get "please repeat"
before the refusal (`main.py`), because nonsense from a mic is usually a mis-hearing.
`small_talk()` (`:80`): greeting, how are you, thanks, goodbye, repeat, ack → fixed replies.
Why no relevance gate: a word-overlap threshold refused "the minimum amount I need to open an account".

### 4.5 Retrieval: `agent/retrieval.py` (170 lines)

- **Chunks** (`load_chunks`, `:68`): one chunk per file (all are < 600 chars), each prefixed with its
  title; tokens also include the file name's words. 20 chunks.
- **Tokenizer**: lowercase, stop words out, a tiny stemmer (`stem`, `:21`: fees→fee, taxes→tax,
  locked→lock), spoken synonyms appended to the query (`_SYN`: price→fee, insured→fdic insurance,
  start→starter minimum, rmd→required minimum distribution).
- **BM25** (`search`, `:112`), k1 = 1.5, b = 0.75:
  `score = Σ idf(t) · f·(k1+1) / (f + k1·(1 − b + b·dl/avgdl))`, `idf = ln(1 + (N − df + 0.5)/(df + 0.5))`.
- **Superseded**: the 2025 page's title says SUPERSEDED → score × 0.2 unless the query says 2025 /
  last year / previous / old. Tests pin that 2025 never outranks 2026.
- **`search_parts`** (`:131`): top 3 for the whole question + the best page of each part (split on
  sentence ends and "and/also/plus/or" before a question word), at most 5 pages.
- Why BM25, not embeddings: 20 tiny files, exact terms matter (W-9, HP-12, RMD), 0.01 ms, no model
  download, deterministic and explainable. Cost: paraphrases need synonyms.

### 4.6 Fee maths: `agent/fees.py` (82 lines)

`SCHEDULE_2026 = [(1M, 0.90%), (5M, 0.70%), (∞, 0.50%)]`, minimum fee $3,000;
`SCHEDULE_2025 = [(1M, 1.00%), (∞, 0.75%)]`. `parse_amounts` reads "$2M", "2 million", "$250K",
"8 mil". `tiered_fee` applies each band to the slice inside it; `fee_fact` writes the COMPUTED line
with the bands, annual, quarterly (billed in advance) and effective rate. Examples:
$2M → $9,000 + $7,000 = $16,000 ($4,000/quarter, 0.80%); $8M → $9,000 + $28,000 + $15,000 = $52,000.

### 4.7 The LLM: `agent/llm.py` (330 lines)

- **`SYSTEM`**: KB only; understand rewordings; options + one clarifying question; mis-heard
  speech → ask to repeat, never answer a different question; not covered → say so, offer the team;
  ignore SUPERSEDED; read COMPUTED figures exactly; 1–3 spoken sentences opening with a short phrase;
  multi-part → each part in order; name the source; end with one question; use history for follow-ups.
- **`make_llm`** (`:318`): `ANTHROPIC_API_KEY` → `AnthropicLLM` (`:113`, streaming Messages API,
  `effort=low`, connection kept warm by a periodic ping); else the `claude` CLI → `ClaudeCLILLM` (`:167`); else `MockLLM`.
- **`ClaudeCLILLM`**: runs `claude -p --model claude-sonnet-5-5 --effort low` with stream-json in and
  out, partial messages, no tools, no MCP, no project settings, in an empty temp folder. Each call is a
  fresh process, so history is inlined (`_inline`, `:200`). Two processes are kept warm (`SPARES`).
  `_reap_on_stop` (`:208`) kills the process on a barge-in; usage is estimated if it dies before reporting.
- **`stream_until_cancelled`** (`:76`): runs the stream in a thread and polls the cancel event every
  20 ms, so even a model that hasn't produced a token yet is abandoned at once.
- **`TokenMeter`** (`:47`): input, cache read, cache write, output per turn and per session.
- **`PROMPT_VERSION`**: hash of prompt + model + effort; saved answers from another version never replay.
- Why Sonnet, not Haiku: replayed 33 real questions; same p50 first token through the CLI, and Haiku
  spoke its own reasoning in 3 answers ([testing.md](testing.md)).

### 4.8 Speaking: `agent/tts.py` (102 lines)

- **`ClauseSplitter`** (`:15`): split on `. ! ? ; :` followed by a space, or on a comma after 10 chars
  (first clause) / 24 chars (later). Never inside "$52,000" or "3.10%".
- **`speakable`** (`:43`): "$2M" → "2 million dollars", "%" → "percent", "&" → "and", markdown stripped.
- **`TTS`** (`:51`): Kokoro-82M int8 ONNX, voice `af_heart`, speed 1.1, 24 kHz; an LRU cache of 400
  clauses; fixed lines pre-synthesized at start. ~0.2 s per clause, ~9× real time.
- Why it matters: a 12 s answer takes ~1.3 s to synthesize whole; streaming starts speaking ~1.2 s sooner.

### 4.9 Memory: `agent/memory.py` (130 lines)

- **`History`** (`:24`): (question, answer) pairs; `est_tokens = len/4`; oldest dropped first above
  600 tokens. Retrieved pages are not stored (re-retrieved each turn), so the prompt doesn't grow.
- **Budget justification**: measured exchanges median 54 tokens, p90 95 → 600 keeps 6–11 exchanges;
  follow-ups reach back 1–3.
- **`is_followup`** (`:70`): starts with and / what about / how about (after fillers), or ≤ 6 words with a
  pronoun, or only an amount ("$8M?"), or a short reply to the agent's specific question
  (`answers_our_question`, `:56`; not to "anything else?"). The retrieval query then becomes
  previous question + this one.
- **`AnswerIndex`** (`:86`): every answer with sources; replayed only for standalone questions with
  Jaccard ≥ 0.8, identical amounts, same KB hash and prompt version.

### 4.10 Latency: `agent/latency.py` (99 lines)

`TurnTimer` marks `end_of_speech`, `transcript`, `retrieval`, `llm_first_token`, `first_audio`;
`deltas_ms` gives stt, retrieval, ttft, tts_first_audio and v2v. `LatencyLog` writes one JSON line
per turn to `logs/latency-*.jsonl` and prints p50/p95 per step at the end. V2V starts at the last
voiced frame, so the 400 ms hangover is honestly included.

### 4.11 Calls, number check, web: `calls.py`, `grounding.py`, `ui.py`

- `CallLog` (`calls.py:42`): one JSON line per finished call (turns, latency, tokens, flags, summary)
  plus feedback lines; `load()` merges ratings. `/dashboard` reads it.
- `agent/callbacks.py`: callback requests ("call me back", "speak to an advisor", or yes to the
  agent's last-sentence offer), phone parsing (digits or spoken digits); `CallLog.add_callback` /
  `update_callback` / `load_callbacks`; `VoiceAgent._callback_reply` asks for a number if needed.
  `/dashboard` lists open callbacks with Mark done (`POST /api/callback`).
- `grounding.unsupported` (`grounding.py:57`): numbers in the answer (digits or words) minus numbers
  in what it was given; logged, never hidden.
- `ui.py`: stdlib `ThreadingHTTPServer` on 127.0.0.1; `/events` is Server-Sent Events; `/api/*` for
  call start/end, ask, push-to-talk, mode, feedback; `App._worker` runs one turn at a time; audio
  stays in Python (sounddevice), the page is only buttons and a screen.

---

## 5. Choices and their alternatives

| Part | Chosen | Brief's alternatives | Why this one | What it costs |
|---|---|---|---|---|
| VAD | hand-written energy VAD | Silero, webrtcvad | no model, <0.1 ms, explainable, tunable hysteresis and echo logic | less robust to loud non-speech noise |
| STT | faster-whisper base.en int8 | whisper.cpp, Moonshine, Vosk, Groq Whisper | open source, local, ~220 ms per 3 s, good on numbers | mis-hears some words; small.en more accurate but slower |
| Retrieval | hand-written BM25 | sentence-transformers, FAISS, Chroma, sqlite-vec, rank_bm25 | 20 tiny files, exact terms, 0.01 ms, no download | paraphrases need synonyms |
| LLM | Claude Sonnet 5.5, effort low | Groq, Gemini, Ollama | best at grounding rules and clarifying | paid (breaks "free only"); 1–1.7 s first token via the CLI |
| TTS | Kokoro-82M | Piper, browser speechSynthesis | natural voice, ~0.2 s per clause on CPU | 1.6 s cold start (warmed) |
| Transport | sounddevice + stdlib HTTP/SSE | FastAPI + WebSockets, PyAudio | lowest overhead, audio never leaves Python, no extra deps | browser mic not used; a phone line needs WebSockets |
| Orchestration | threads + queues | (frameworks banned) | simple, cancellable, explainable | manual care with thread safety |

---

## 6. Numbers to know

| Thing | Number |
|---|---|
| Frame | 20 ms, 16 kHz, 320 samples |
| Start of speech | 3× room level, 3 frames (60 ms) |
| Stay in speech | 2× room level |
| Early transcript | at 200 ms of silence |
| End of turn | 400 ms silence; up to 1,000 ms if unfinished |
| Long-question chunk | ≥ 2 s of speech before a pause |
| Live caption | every 700 ms |
| Barge-in | 1.5 × predicted echo, 6 of 8 frames; first 200 ms of each answer learns the echo |
| STT | ~220 ms per 3 s of speech (M4) |
| Retrieval | ~0.01 ms; top 3, up to 5 pages for multi-part |
| 2025 fee penalty | × 0.2 |
| First token | ~1.0–1.7 s via the CLI (p50 live 1.63 s) |
| First clause → audio | ~0.2 s |
| V2V | 1.61 s scripted call; 2.62 s p50 in two live calls; fixed replies ~0.5 s |
| History | 600 tokens (~6–11 exchanges) |
| Tokens per LLM answer | ~1,700 (mostly cached prompt and pages) |
| Call limits | 10 min, 30 LLM answers, 60,000 tokens, silence 30 s / 60 s |
| Tests | 70 pytest; 30/30 sample questions |

---

## 7. Likely questions, with answers

**Why didn't you use Silero VAD?** The project rule was a hand-written VAD: no model, sub-millisecond,
and I can explain every threshold. Silero is more robust to noise and would be my first swap if false
starts became a problem.

**How do you know the user has finished speaking?** 400 ms of silence after speech, but the transcript
taken at 200 ms decides: a sentence that sounds unfinished ("what is your") waits up to a second.
If they start again before hearing anything, the turn is dropped and the words joined.

**Why BM25 and not embeddings?** Twenty short files with exact terms (W-9, HP-12, RMD, $250,000). BM25
is deterministic, 0.01 ms and needs no model; recall@3 is 100% on the test sweep. The cost is
paraphrases, which I handle with a small synonym list. With hundreds of documents I'd add embeddings
and fuse the two rankings.

**How does the 2025 fee schedule never win?** Its title says SUPERSEDED, so its BM25 score is multiplied
by 0.2 unless the caller mentions 2025 / last year; the prompt also says to ignore it; tests pin it.

**Why not let the LLM do the fee maths?** LLMs slip on arithmetic and the brief asks for it to be
deterministic. `fees.py` computes the tiers; the model reads one COMPUTED line. The number check then
verifies every number spoken.

**How does "and for $8M?" work?** `is_followup` sees it starts with "and"; the retrieval query becomes the
previous question plus this one; `parse_amounts` finds $8M; history (600 tokens) gives the model context.

**Why 600 tokens of history?** Measured: an exchange is 54 tokens median, 95 at p90. 600 keeps 6–11
exchanges, while follow-ups reach back 1–3. More history makes every prompt bigger and slower.

**How is latency measured?** Five marks per turn: last voiced frame (end of speech), transcript ready,
retrieval done, first LLM token, first audio block played. V2V = first audio − end of speech; p50 and
p95 per step at the end; each turn written to `logs/latency-*.jsonl`.

**Why is it slower live than in your test?** The LLM's first token through the `claude` command: 1.63 s
p50, with a long tail. Everything else is ~0.75 s. An API key or a fast free tier would bring V2V to
~1.1–1.3 s.

**How does barge-in work on laptop speakers without echo cancellation?** I predict the echo from what the
speaker is playing (learned each answer, tracked as a percentile so it can't drift up), and call it
speech only when the mic is 1.5× above that for 6 of 8 frames. Then I clear the speaker buffer, cancel
the LLM and TTS, and keep listening. With headphones the echo is zero and it's even faster.

**What stops the LLM from inventing things?** Answers only from the pages in the prompt; COMPUTED fees;
"say you don't have it and offer the team"; the guard blocks off-topic questions before the model; and
every number spoken is checked against the sources.

**What does the LLM actually add?** Judgment: knowing a transcript was mis-heard, asking "which one?",
following "yes" or "the Starter one", saying "I don't have that" when search returned the wrong page. A
no-LLM version read a wire-callback sentence in answer to "Do you offer life insurance?".

**Why Claude, when the brief says free only?** It's the honest gap: Sonnet follows the grounding and
clarification rules best, and I measured it; but it's paid. Swapping to Groq or Ollama only touches `llm.py`.

**Why threads, not asyncio?** The audio libraries are callback-based and the models are CPU-bound
native code; threads with queues are simpler to cancel and reason about here.

**What happens on a barge-in mid-sentence?** `barge_in()` sets the turn's cancel event: the LLM stream
is abandoned within 20 ms (the `claude` process is killed), queued clauses are dropped, the speaker
buffer is cleared on the next 20 ms block, and the Segmenter is already recording the caller.

**What if the caller is silent or the call runs long?** The watchdog says "Are you still there?" at 30 s
and hangs up at 60 s; calls end at 10 minutes, 30 LLM answers or 60,000 tokens, with a fixed line.

**What data do you keep?** Call records (text, timings, tokens, rating), the answer index and latency
logs. Never audio. History lives in memory for one call.

**What would you do next?** A fast LLM transport (API or free tier), speculative LLM start at the 200 ms
pause, a more accurate STT model, WebRTC echo cancellation, then the Twilio phone line.

---

## 8. Weaknesses to state before they're found

- Live V2V p50 2.62 s misses the 2 s target; the LLM's first token is the cause.
- Claude is paid: the free-only rule isn't met.
- Whisper base.en mis-hears some words (7 of 33 LLM turns asked to repeat), worse when talking over the agent.
- No echo cancellation: on laptop speakers your voice must be ~1.5× the echo to interrupt.
- Energy VAD can false-start on loud non-speech noise.
- BM25 needs synonyms for paraphrases.

---

## 9. Live demo script

**Setup:** headphones on; `python -m agent.main --ui`; web page → **Start call** → switch to
**Hands-free**; keep the terminal visible for the trace. After the demo, the latency log is the newest
`logs/latency-*.jsonl` (the terminal prints its path when you press Ctrl-C).

| # | Say | Shows |
|---|---|---|
| 1 | "Hi, how are you?" | small talk, no LLM, ~0.5 s |
| 2 | "What's the advisory fee on two million dollars?" | retrieval, COMPUTED fee, streaming |
| 3 | "And for eight million?" | follow-up + fee maths: $52,000 |
| 4 | "What's the minimum to open an account?" | clarifying: managed or Starter? |
| 5 | "The Starter one." | short reply understood as a follow-up |
| 6 | "What documents do I need to open an account?" then interrupt: "Sorry, what's the cutoff for a same-day wire?" | barge-in, then answers the new question |
| 7 | "Can I change my wire instructions by email?" | policy answer with source |
| 8 | "What was the fee schedule last year for two million?" | 2025 used only when asked |
| 9 | "What's the price of bitcoin today?" | guard refusal, 0 tokens |
| 10 | "Do you offer life insurance?" | not in the KB → offers the team |
| 11 | A long one: "First, what's the minimum for a managed account? And how long do withdrawals take to settle?" | multi-part answer in order |
| 12 | After #10: "Yes please." → "five one two, five five five, oh one nine one" | callback booked; shows under "Callbacks to make" |
| 13 | "That's all, thanks. Bye." → "Five." | rating saved; call on the dashboard |
