# The brief, checked against real calls

Source of truth: [`CANDIDATE_BRIEF.md`](../CANDIDATE_BRIEF.md). Evidence: the call records behind
`/dashboard` (`data/calls.jsonl`) from two real spoken calls on the MacBook (26 turns, 21 LLM answers,
web page, built-in mic and speakers, Sonnet 5.5 through the `claude` CLI), plus the scripted call
test (`scripts/eval_call.py`).

## Live calls in numbers

| Measure (LLM answers) | p50 | p95 | Max |
|---|---|---|---|
| **Voice-to-voice** (end of speech → first audio) | **2.62 s** | 4.25 s | 6.13 s |
| End of speech → final transcript | 520 ms | 660 ms | 940 ms |
| LLM first token (after retrieval) | 1.63 s | 3.54 s | 5.15 s |
| First token → first audio | 225 ms | 442 ms | 1.17 s |
| Retrieval | 0.2 ms | | |

- Under 2 s: 6 of 21 answers. Under 1.2 s: 0. Over 3 s: 6.
- Per call: 2.24 s p50 (rated 4/5) and 3.33 s p50 (rated 3/5).
- The scripted call test reached 1.61 s p50 (max 2.41 s); live calls are slower mostly because of
  the LLM's first token through the CLI.
- 10 interruptions handled. 0 answers with a number that wasn't in their sources. 6 of 21 LLM answers
  asked the caller to repeat (mis-heard speech).

## Must have

| # | Requirement | Status | Evidence / gap |
|---|---|---|---|
| 1 | Hands-free turns | ✅ Met | Energy VAD decides the end of the turn. The terminal app is hands-free; on the web page, switch to **Hands-free** (it opens in hold-to-talk). |
| 2 | Streaming end to end | ✅ Met | LLM tokens stream; speech starts on the first clause, ~0.2 s after the first token. |
| 3 | Retrieval | ✅ Met | 20 files chunked and BM25-indexed; every answer names its source; 2025 fees score ×0.2 unless asked; pinned by tests. |
| 4 | Barge-in | ✅ Met, with a caveat | Audio stops within 94–280 ms of the caller starting to talk (tests and scripted call). Over laptop speakers the caller's voice must be ~1.5× the agent's echo, and words said over the agent are often mis-heard. |
| 5 | Conversation memory | ✅ Met | "And for $8M?" works (follow-up + fee maths). 600-token budget justified by measured exchange sizes (median 54 tokens). |
| 6 | Latency logging | ✅ Met | Every turn prints stt → retrieval → TTFT → first audio and V2V; p50/p95 at the end; `logs/latency-*.jsonl`. |
| 7 | README | ✅ Met | Architecture sketch, components and why, latency table, weaknesses, next steps. |

## Targets

| Target | Status |
|---|---|
| Voice-to-voice p50: < 1.2 s excellent, < 2 s passes, > 3 s fails | ⚠️ **Not met live: 2.62 s** (between pass and fail). Scripted test: 1.61 s (passes). |
| Retrieval < 50 ms | ✅ 0.01–0.2 ms |

## Rules

| Rule | Status |
|---|---|
| 1. Free only | ❌ **Not met by the default.** Sonnet is paid. A free local model (Llama 3.2 3B via Ollama) was tested on the 33 questions: as fast, but it got a fee wrong and invented answers, so Sonnet stays (the user's decision). Groq / Gemini free tiers are built in but untested on real calls. Everything else (Whisper, Kokoro, BM25, VAD) is free and open source. |
| 2. Wire the pipeline yourself | ✅ No voice framework; threads and queues written here. |
| 3. Explain every line | Docs in this folder; walkthrough in [architecture.md](architecture.md). |
| 4. Answer only from `kb/`; otherwise say so and offer the team | ✅ Guard + prompt rules + number check (0 unsupported numbers live). |

## Stretch goals

| Goal | Status |
|---|---|
| Retrieval on partial transcripts | ✅ Live captions every 700 ms and pause chunks, each retrieved before the caller finishes |
| Deterministic arithmetic | ✅ `fees.py` computes every fee; the number check verifies what was said |
| Warm-up and caching | ✅ Models warmed, fixed replies pre-synthesized, two `claude` processes kept warm, answer index |
| Phone-line paragraph | ✅ [phone-line.md](phone-line.md) |

## What to improve, most impact first

1. **LLM first token (the main reason live V2V misses the 2 s target).** Through the `claude` CLI it
   is 1.63 s p50 and 3.5 s p95. A back-end with a fast first token would bring V2V to roughly
   0.5 s (transcript) + 0.3–0.5 s (first token) + 0.2 s (first audio) ≈ **1.1–1.3 s**:
   - **Groq free tier** (e.g. Llama 3.3 70B), typically a few hundred ms to the first token, and it
     also satisfies the free-only rule; or
   - an **Anthropic API key** (typically ~0.5 s), still paid.
   Only `agent/llm.py` changes. Project rules currently fix the runtime model to Claude Sonnet 5.5,
   so this is a decision to make first.
2. **Free-only rule.** Same fix as 1 (Groq or Gemini free tier, or Ollama locally).
3. **End of speech → transcript (520 ms).** Start the LLM speculatively on the transcript taken at the
   200 ms pause when the sentence sounds finished, and cancel it if the caller keeps talking
   (call limits already cap the tokens). Saves ~300 ms.
4. **Mis-hearing (6 of 21 answers asked to repeat).** Try Whisper `small.en` or `distil-large-v3`
   (more accurate, measure the extra time), add a few firm-specific words to the Whisper prompt,
   and use a wired or built-in mic.
5. **Talking over the agent on laptop speakers.** Use headphones for the demo; add WebRTC echo
   cancellation so the first words of an interruption are clean.
6. **Demo setup.** Open the web page in hands-free mode (or use the terminal app), use headphones, and
   keep `logs/latency-*.jsonl` from the demo: it is one of the hand-in items.
