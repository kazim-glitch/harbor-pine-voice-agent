# How a call behaves

What the caller experiences, and which part of the code is responsible.

## Opening and small talk

- The agent opens the call: "Good evening, thanks for calling Harbor and Pine Wealth. I can help
  with our fees, accounts, wires and withdrawals, retirement questions and office hours. What can I
  help you with today?" With a caller name, it greets them by first name (`dialog.opening`).
- "Hi", "how are you", "thanks", "okay", "say that again" get fixed replies with no LLM call
  (`guard.small_talk`). "Again" replays the last answer.

## Answering from the knowledge base only

- Answers come only from the 20 pages in `kb/`. There are no web, news or price lookups.
- If the pages don't cover something ("Do you offer life insurance?"), the agent says so and offers
  to connect the caller with the team.
- Every answer names its source in a short phrase ("That's from our 2026 fee schedule").

## Clarifying instead of refusing

The LLM is told to understand rewordings and to ask **one** question when the pages hold several
answers:

> Caller: What's the minimum amount of money I need to open an account?
> Agent: For a managed account, the minimum is $250,000, while the Starter Portfolio starts at
> $25,000 with no dedicated advisor. Which one are you interested in?
> Caller: The Starter one.
> Agent: The Starter Portfolio opens from $25,000 at a flat 0.60% annual fee...

A short reply to the agent's own question ("yes", "the managed one") is treated as a follow-up.

## Follow-ups

"And for $8M?" after a fee question is joined with the previous question, retrieved again, and the
fee is recomputed by `fees.py`: $8,000,000 → $52,000 a year, $13,000 a quarter. History keeps the last
exchanges within **600 tokens** (measured exchange: median 54 tokens, p90 95), enough for follow-ups
that reach back 1–3 turns.

## Long, multi-part questions

> "I'm moving my retirement savings over. First, what's the minimum for a managed account? And what's
> the fee on two million? Also, how long do withdrawals take to settle?"

Each part is transcribed at the caller's pauses while they are still talking, each part gets its
own page, and the answer covers every part in order (up to three; more are offered afterwards).
If one part was mis-heard, the agent answers the others and asks about that one.

## Mis-heard speech

Spoken turns are marked "speech-to-text, may be mis-heard" for the LLM. If a transcript makes no
sense, the agent asks the caller to repeat instead of guessing. Words with nothing about the firm in
them get "Sorry, I didn't catch that" first; a second miss in a row gets the polite refusal.

## Refusals (no LLM, 0 tokens)

The scope guard (`agent/guard.py`) answers these with a fixed line before the LLM:
web/news/prices ("What's the price of bitcoin?"), general knowledge, prompt injection ("ignore your
instructions"), creative asks, arithmetic, and questions with no word about the firm.
Add new abuse cases to `samples/questions.txt` as `REFUSE` lines.

## Fees: no LLM arithmetic

`agent/fees.py` holds the 2026 tiered schedule (and the superseded 2025 one). Any dollar amount in a
fee question becomes a COMPUTED line in the prompt, and the LLM reads it out. 2026 always wins over
2025 unless the caller asks about 2025 or last year.

## Interrupting the agent (barge-in)

- **Hands-free:** start talking while the agent speaks; the audio stops within about 300 ms and the
  agent listens. Over laptop speakers your voice must be ~1.5× louder than the agent's echo at the mic;
  headphones remove the echo entirely.
- **Hold-to-talk:** pressing the button (or Space) stops the agent at once.
- If you talk again before hearing any of the answer, the agent drops that answer and joins your
  words into one question.

## Asking for a person: callbacks

"Can someone call me back?", "I'd like to speak to an advisor", or "yes" when the agent has just
offered to connect you with the team: the agent books a callback (no LLM). If it doesn't have your
number it asks for it, then reads it back: "Thanks. I've asked our team to call you back at 5 1 2,
5 5 5, 0 1 9 1. They're available 8 AM to 6 PM Central Time, Monday to Friday." The team sees it on
the dashboard under **Callbacks to make**.

## Ending a call

- "Bye" / "that's all": the agent asks "how would you rate this call, from one to five?" and saves
  the answer with the call. A real question instead of a rating is answered normally.
- The web page also shows a 1–5 card with an optional comment after every call.
- **Limits** end a call with a fixed line and no LLM call:

| Limit | Default (`agent/config.py`) |
|---|---|
| Call length | 10 min (`--max-call-min`); "about a minute left" said once at 9 min |
| LLM answers | 30 per call |
| Tokens | 60,000 per call |
| Silence | "Are you still there?" at 30 s, hang up at 60 s |

Outside a call nothing reaches the LLM.
