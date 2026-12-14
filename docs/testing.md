# Testing and measuring

Four tools, from fastest to most realistic. Run them after any change to the speech path
(listening, transcription, retrieval, prompt, speaking); the numbers below are on an Apple M4.

## `pytest -q` — unit and behaviour tests (offline, ~5 s)

70 tests, no microphone, speaker, model download or LLM needed (a fake `claude` CLI and a mock LLM
stand in). They pin, among others:

- retrieval: every sample question reaches its page; 2025 fees never outrank 2026; multi-part
  questions retrieve every part; spoken synonyms ("insured" → cash sweep / FDIC);
- fee maths for every tier and the minimum fee;
- the guard refuses abuse with 0 tokens but lets reworded real questions through;
- follow-ups ("and for $8M?"), short replies to the agent's question, history budget;
- listening: soft syllables don't end the turn, unfinished sentences hold it open, lead-in words,
  pause chunks, talking again before the answer joins the words;
- barge-in: echo alone never stops the agent; a voice over the echo stops it within 300 ms, also
  12 s into a long answer with a wobbling echo and clicks; the LLM stream stops before its first token;
- call records per caller, spoken and page ratings, the dashboard API, call limits, silence watchdog;
- the number check ("eight million" = 8,000,000).

## `python scripts/run_samples.py` — 30 graded questions (real LLM, ~1 min)

19 questions that must be answered from the right page and 11 that must be refused, from
`samples/questions.txt`. Prints pass/fail per question, latency p50 and token totals.
Last run: **30/30**, voice-to-voice p50 1.10 s (typed questions: no transcription step).

## `python scripts/bench.py [--llm]` — per-component latency

| Step | Measured (M4) |
|---|---|
| Retrieval | 0.01 ms |
| Speech-to-text, 3 s of speech | 219–259 ms warm |
| First spoken clause | ~196 ms warm (1.3–1.6 s cold, so it is warmed at startup) |
| Whole 12 s answer | ~1.3 s to synthesize (9× real time); streaming starts speaking ~1.2 s sooner |
| Speaker buffer | 18 ms built-in; Bluetooth adds ~150–250 ms |

`--llm` adds 5 real LLM calls (turn 1 vs turns 2–5, whole answer).

## `python scripts/eval_call.py` — a whole spoken call in real time (real LLM, ~4 min)

A scripted caller (a second Kokoro voice, room noise at the MacBook mic's measured level, and the
agent's own voice leaking back from the speaker) makes a 15-turn call through the real hands-free
path: small talk, a three-part question, "and for eight million?", two interruptions, a refusal, an
unknown topic, a clarification, goodbye and a spoken rating. Each turn is graded:

| Check | Meaning |
|---|---|
| fast | end of caller speech → first agent audio |
| grounded | every number spoken appears in what the agent was given |
| right page / figures | the expected `kb/` pages were used and the expected amounts said |
| stopped < 300 ms | after the caller cuts in, the audio stopped in time |

Last run (Sonnet 5.5 via the `claude` CLI):

| Bar | Result |
|---|---|
| Feels fast | voice-to-voice p50 **1.61 s** on LLM answers (max 2.41 s); fixed replies 0.49 s |
| Never makes things up | every LLM answer's numbers traced to its pages; unknown topic → offers the team |
| Stops when interrupted | audio stopped **200 ms** and **94 ms** after the caller started talking |

Remaining misses come from Whisper mis-hearing the synthetic voice ("withdrawals" → "with? The
rules"); the agent then asks the caller to repeat that part instead of guessing.
Results are saved to `logs/eval-call-*.json`, and the call appears on the dashboard as
"Scripted caller".

## Sonnet 5.5 vs Haiku 5.5 (same 33 questions, same prompt and pages)

Every LLM question from the recorded calls was replayed in call order (so follow-ups keep their
context) through both models via the `claude` CLI at effort low.

| | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|
| First token p50 | 992 ms | 985 ms |
| First token p95 | 4.2 s | 3.1 s |
| Whole answer p50 | 1.47 s | 1.29 s |
| Tokens (33 turns) | 60,035 | 61,023 |
| Same kind of reply (answer / clarify / don't know / repeat) | | 27 of 33 |
| Spoke its own reasoning aloud | 0 | **3** ("The caller asked about fees on two amounts… Answer each in order") |
| "2 billion… 2 million" self-correction | understood: $16,000 | quoted the $2 billion fee too |

Through the CLI the process overhead dominates, so Haiku isn't faster at p50. Haiku narrated its
instructions in 3 of 33 answers, which a voice agent would read out to the caller. **Sonnet stays.**
The speed lever is the LLM transport (API key or a free fast tier), not the model size.

## Sonnet 5.5 vs a free local model (Llama 3.2 3B via Ollama)

The same 33 questions, same prompt, pages and computed fees, on the MacBook's GPU (2.6 GB, loaded at start-up).

| | Sonnet 5.5 (`claude` CLI) | Llama 3.2 3B (Ollama) |
|---|---|---|
| First token p50 / p95 | 992 ms / 4.2 s | 1,007 ms / **2.5 s** |
| Whole answer p50 | 1.47 s | 2.26 s |
| Fee on $2M in a three-part question | $16,000 ✅ | **$9,000** ❌ (repeated one band, ignored the computed total) |
| Not in the knowledge base (life insurance) | "I don't have that; I can connect you with the team" ✅ | invented framing ("we're not an insurance company…") ❌ |
| Clear questions ("What documents do I need…?") | answered ✅ | "I didn't catch that" ❌ |
| Endings | one natural question ✅ | copied the prompt's example into unrelated answers ❌ |

Fast enough, not accurate enough: **Sonnet stays the default**. The wrong fee also passed the number
check, because $9,000 appears in the computed line as a band; the check proves numbers come from the
sources, not that the right one was used.
