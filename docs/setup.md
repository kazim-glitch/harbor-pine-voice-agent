# Running it on your own machine

Tested from a fresh clone of this repo on macOS (Apple Silicon) with Python 3.11 and 3.14:
install, all 70 tests, an offline call, and real speech in and out.

## What you need

| | |
|---|---|
| OS | macOS (tested). Linux should work: install PortAudio first (`sudo apt install libportaudio2`). Windows is untested. |
| Python | **3.11–3.13 recommended.** 3.14 works, but pip falls back to an older kokoro-onnx (0.4.7) and the install is slower. |
| Disk | ~350 MB for the virtual environment, plus the speech models (Kokoro ~120 MB, Whisper base.en) |
| Audio | a microphone and speakers. **Headphones** make hands-free and interruptions work best (no echo). Avoid Bluetooth headset mics: the agent picks the built-in mic by default. |
| LLM | one of the three options below |

## Install (about 3 minutes)

```bash
git clone https://github.com/kazim-glitch/harbor-pine-voice-agent
cd harbor-pine-voice-agent
python3 -m venv .venv            # macOS has no `python` command, only python3
source .venv/bin/activate
pip install -r requirements.txt  # ~2 min
bash scripts/download_models.sh  # Kokoro voice (~120 MB from GitHub) + Whisper base.en (from Hugging Face)
pytest -q                        # 70 tests, offline, ~10 s
```

## Pick the LLM

**Default: Claude Sonnet 5.5** (effort low), the model that did best on real call questions. Either
sign in once with Claude Code (`claude`, then `/login`) and the agent drives the `claude` CLI, or put
`ANTHROPIC_API_KEY=` in `.env` (git-ignored; the agent reads it itself). The API is faster to the first word.

**Other LLMs** are built in. Set `LLM_PROVIDER` in `.env`; Sonnet stays the fallback if they fail:

| `LLM_PROVIDER` | Needs | Notes |
|---|---|---|
| `groq` | `GROQ_API_KEY` from [console.groq.com](https://console.groq.com) (free tier, no card) | not yet tested on real calls |
| `gemini` | `GEMINI_API_KEY` from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (free tier) | not yet tested on real calls |
| `xai` | `XAI_API_KEY` from [console.x.ai](https://console.x.ai) (paid credits) | prefers fast non-reasoning Grok models |
| `ollama` | [Ollama](https://ollama.com) running locally (`brew install ollama`, `ollama serve`, `ollama pull llama3.2:3b`) | free and private, but Llama 3.2 3B got a fee wrong and invented answers in testing |
| `mock` | nothing | offline canned answers, for trying the pipeline |

The model is picked at start-up from what the key can use; set `GROQ_MODEL` / `GEMINI_MODEL` /
`XAI_MODEL` / `OLLAMA_MODEL` to choose. With no Claude at all, the agent uses whichever of these is
available. Keys are matched to providers by their prefix, so a key on the wrong line isn't sent to
the wrong company.

## Run

```bash
python -m agent.main --ui                        # web page: http://127.0.0.1:8765 (dashboard at /dashboard)
python -m agent.main                             # terminal, hands-free (headphones recommended)
python -m agent.main --text                      # type questions, hear the answers
python -m agent.main --text --mock-llm --no-audio  # fully offline smoke test
python -m agent.main --caller "Dana Reyes" --caller-id C-42   # file the call under a caller
python -m agent.main --max-call-min 5            # shorter call limit
```

On the web page, press **Start call**, then either hold the green button (or Space) while you talk,
or switch to **Hands-free** and just talk. The terminal that started the agent shows a live trace of
every turn (see [operations.md](operations.md)).

The first time, macOS asks to let your terminal app use the microphone: allow it, then restart the
agent. Use `--mic "<part of the device name>"` to pick a different microphone.

## Check it on your machine

```bash
python scripts/run_samples.py     # 30 graded questions (needs a real LLM)
python scripts/bench.py           # latency of each component on this machine
python scripts/eval_call.py       # a 15-turn spoken call in real time, graded (needs a real LLM, ~4 min)
```

See [testing.md](testing.md) for what each one checks and the last results.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python: command not found` | use `python3 -m venv .venv`; inside the venv `python` works |
| `[llm] no ANTHROPIC_API_KEY and no claude CLI -> using MockLLM` | set a key or sign in to `claude` (see above) |
| The agent mis-hears you a lot | use the built-in mic or a wired one, not a Bluetooth headset; speak after the greeting ends |
| It interrupts itself, or won't stop when you talk | laptop speakers leak into the mic: use headphones |
| `Address already in use` | another copy is running; stop it, or use `--port 8766` |
| First answer is slow | the first run downloads Whisper; later starts load in ~4 s |
