# Harbor & Pine voice agent: docs

A hands-free speech-to-speech agent for Harbor & Pine Wealth (a fictional firm). You talk to it out
loud; it answers out loud, only from the 20 pages in `kb/`, streams end to end, stops when you
interrupt, and logs latency and tokens for every turn.

| Doc | What's in it |
|---|---|
| [walkthrough.md](walkthrough.md) | **Study guide:** 20-minute walkthrough script, one question traced through the code, every component in depth with line numbers, choices vs alternatives, numbers to know, likely questions with answers, demo script |
| [setup.md](setup.md) | Running it on your own machine: requirements, install, LLM options, commands, troubleshooting |
| [architecture.md](architecture.md) | How it works: the pipeline, each component and file, threads, where the time goes |
| [conversation.md](conversation.md) | How a call behaves: clarifying, follow-ups, long questions, refusals, interruptions, rating, limits |
| [operations.md](operations.md) | Call records per caller, the dashboard, the live terminal trace, logs, tokens, data kept |
| [testing.md](testing.md) | pytest, the 30 sample questions, the latency bench and the spoken call test, with last results |
| [requirements.md](requirements.md) | The original brief checked against real calls, and what to improve |
| [phone-line.md](phone-line.md) | Plan for putting it on a phone line with Twilio Media Streams |

Also in the repo: [`CANDIDATE_BRIEF.md`](../CANDIDATE_BRIEF.md) (the original task),
[`CLAUDE.md`](../CLAUDE.md) (rules for anyone changing the code) and the top-level
[`README.md`](../README.md) (overview, latency budget, known weaknesses).
