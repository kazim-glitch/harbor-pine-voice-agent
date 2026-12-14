# Operations: calls, dashboard, logs, data

## Who is calling

Every call is filed under a caller:

- **Web page:** optional name and customer ID on the start screen (kept in the browser for next time).
- **Terminal:** `python -m agent.main --caller "Dana Reyes" --caller-id C-42`.
- **No ID given:** the call is filed under `guest`.
- **Phone number (optional):** on the start screen or `--caller-phone`; used for callbacks.
- **Phone line (future):** the caller's number.

## Callbacks: who the team has to call

The agent books a callback when the caller asks for a person ("can someone call me back?", "I'd
like to speak to an advisor", "connect me with the team") or says yes when its last sentence offered
the team ("Would you like me to connect you with the team?"). It's a fixed reply with 0 tokens:

1. If the number is known (start screen, `--caller-phone`, or said earlier in the call), it confirms
   at once and reads the number back digit by digit.
2. Otherwise it asks "What's the best phone number to reach you?" and reads digits or spoken digits
   ("five one two, five five five…", "double five"). If the caller moves on to a new question instead,
   the callback is filed without a number and the question is answered.

Each callback is a line in `data/calls.jsonl`:

```json
{"type": "callback", "callback_id": "cb-1a2b3c4d", "status": "open", "requested": 1797267082.9,
 "call_id": "20261214-215101-9f3e", "caller": {"id": "C-1029", "name": "Priya Shah", "phone": null},
 "phone": "(512) 555-0191", "reason": "Do you offer life insurance?",
 "request": "Yes, can someone call me back about that?", "agent_said": "...connect you with the team?"}
{"type": "callback_update", "callback_id": "cb-1a2b3c4d", "status": "done", "note": "", "ts": 1797268000.0}
```

`reason` is the topic: the request itself if it names one ("…about moving my IRA"), otherwise the
caller's last real question in that call. The dashboard's **Callbacks to make** section lists open
callbacks oldest first (who, number, what it's about, a link to the call) with a **Mark done** button;
"show done" brings back finished ones, which can be reopened.

## Call records: `data/calls.jsonl`

One JSON line per finished call, plus one line per rating:

```json
{"type": "call", "call_id": "20261214-204822-a9ea", "caller": {"id": "C-42", "name": "Dana Reyes"},
 "channel": "web", "started": 1797262089.6, "ended": 1797262310.2, "end_reason": "caller said goodbye",
 "turns": [{"question": "...", "answer": "...", "sources": ["03-fees-2026.md"], "blocked": null,
            "followup": false, "interrupted": false, "spoken": true,
            "latency": {"stt": 460, "retrieval": 0.2, "ttft": 1016, "tts_first_audio": 263, "v2v": 1740},
            "usage": {"input_tokens": 4, "cache_read_input_tokens": 732,
                      "cache_creation_input_tokens": 849, "output_tokens": 75},
            "unsupported": [], "history_tokens": 287}],
 "summary": {"turns": 14, "llm_turns": 11, "p50_v2v": 1880, "tokens": {"total": 20232}, "...": "..."}}
{"type": "feedback", "call_id": "20261214-204822-a9ea", "rating": 4, "comment": "", "via": "page"}
```

`end_reason` says how the call ended: caller said goodbye, caller ended the call, call time limit,
LLM answer limit, token limit, or no speech for 60 s. Offline runs (`--mock-llm`) write to
`data/calls.mock.jsonl` so canned answers never mix with real ones.

## Dashboard: `http://127.0.0.1:8765/dashboard`

Served by the same process as the call page (`python -m agent.main --ui`), refreshed live when a turn
finishes.

- **Callbacks to make** (top): open callbacks with the caller, phone number (click to call), what
  it's about, a link to the call, and Mark done.
- **Tiles:** calls and callers; voice-to-voice p50 for LLM answers against the 2 s target (and how
  many were under it); fixed-reply p50; tokens per call and per answer; share of input read from the
  prompt cache; "never makes things up" (answers whose numbers all traced to their pages);
  average rating; interruptions and refusals.
- **Callers table:** calls, turns, p50, tokens, rating per caller; click one to filter.
- **Calls table:** each call with length, turns, tokens, flags, rating and comment, how it ended.
- **Call detail:** every turn, with the question and answer, the pages used, a voice-to-voice bar
  against the 2 s line (hover for the split by stage), and tokens in / cache / out.

## Live trace in the terminal

The process that serves the page prints every step as it happens:

```
[call 20261214-204822-a9ea] Kazim (id guest) via web
[hearing] "I need to know what's the advisory fee on" -> 03, 10, 04       live caption + pages found
[hearing · pause] "...the advisory fee on 2 million." -> 03, 10, 05       transcript at a pause
[you] I need to know what's the advisory fee on 2 million. (transcript 520 ms after you stopped)
[route] LLM claude-sonnet-5-5 effort=low | pages 03-fees-2026, 10-onboarding-documents
[fees] COMPUTED (current 2026 schedule) for $2,000,000: ... = $16,000 per year ...
[llm] first token 1444 ms after you stopped
[agent] Got it, two million, the advisory fee is $16,000 per year...       streamed as it arrives
[turn 2] stt 520.2ms | retrieval 0.2ms | ttft 923.6ms | tts 196.9ms | V2V 1640.9ms
[done] V2V 1.64 s | tokens in 4 + cache read 732 + cache write 906, out 78 | history 0/600 | numbers checked
[barge-in] audio cleared 0.1 ms after detection (120 ms of speech) - listening
[limit] caller quiet / time running out
[call 20261214-204822-a9ea] ended (caller ended the call) | 14 turns, 11 to the LLM | V2V p50 1.88 s | tokens 20,232 ...
[call 20261214-204822-a9ea] caller rating: 4/5 (via page)
```

Ctrl-C prints the session's latency p50/p95 and token totals.

## Files written at runtime

| Path | Contents | In git? |
|---|---|---|
| `data/calls.jsonl` | call records and ratings | no |
| `data/answer_index.jsonl` | every answer with its sources and KB hash (repeat questions replay from it) | no |
| `logs/latency-*.jsonl` | one line per turn: stage timings, tokens, flags | no |
| `logs/eval-call-*.json` | results of `scripts/eval_call.py` | no |
| `models/` | Kokoro model files | no |

**No audio is ever stored.** Conversation history lives in memory for one call only. A new call
starts with an empty history.

## Tokens

Every LLM call records input, prompt-cache read, cache write and output tokens. They appear per
turn in the terminal, per call in `data/calls.jsonl` and on the dashboard, and as session totals
when the process ends. Fixed replies (small talk, refusals, rating, limits) use 0 tokens.
A typical answer is ~1,700 tokens, most of it cached system prompt and pages.

## Tuning

All limits and thresholds live in `agent/config.py`: VAD ratios and hangovers, barge-in margin,
history budget, call limits (`CALL_MAX_S`, `CALL_MAX_LLM_TURNS`, `CALL_MAX_TOKENS`,
`IDLE_CHECK_S`, `IDLE_HANGUP_S`), model names and voices.
