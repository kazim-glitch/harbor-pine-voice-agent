"""End-to-end test of the brief's bar, in real time, on this machine:
"it should feel fast, it should never make things up, and it should stop talking when you interrupt it."

A scripted caller (a second Kokoro voice + room noise at the MacBook mic's measured level) talks to the
real hands-free pipeline: energy VAD + endpointing, Whisper, guard, retrieval, fee maths, the LLM,
Kokoro. The speaker is simulated (silent) but its echo is fed back into the mic, like laptop speakers.

Checks per turn:
  fast        voice-to-voice latency (end of caller speech -> first agent audio)
  grounded    every number the agent says appears in what it was given (kb pages, COMPUTED fee
              lines, the caller's own words); off-topic asks are refused or answered "I don't have that"
  right page  the expected kb/ page(s) were retrieved; expected figures were said
  interrupt   the caller cuts in while the agent talks: audio must stop < 300 ms after they start

  python scripts/eval_call.py               # real LLM (API key or claude login), ~4 min, ~12 LLM calls
  python scripts/eval_call.py --mock-llm    # offline: pipeline + timing only
"""
import argparse
import collections
import json
import queue
import re
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent import config  # noqa: E402

ROOM_RMS = 0.010            # measured on the MacBook Pro microphone
ECHO_GAIN = 0.3             # laptop speakers leaking into the mic (caller is closer than the speaker)
CALLER_LEVEL = 0.6          # caller voice gain at the mic
CALLER_VOICE = "am_michael"
DONT_KNOW = re.compile(r"don't have|do not have|not sure|don't know|connect you|our team|not something|"
                       r"isn't something|outside what", re.I)

# (caller says, expected pages, figures that must be said, kind, interrupt: (after_s, (says, pages, figures, kind)))
CALL = [
    ("Hi, how are you doing?", [], [], "smalltalk", None),
    ("I'm thinking about moving my retirement savings over to you. First, what's the minimum to open a "
     "managed account? And what would the advisory fee be on two million dollars? Also, how long do "
     "withdrawals usually take to settle?", ["04", "03", "06"], [250_000, 16_000, 3], "answer", None),
    ("And for eight million?", ["03"], [52_000], "answer", None),
    ("What documents do I need to open an account?", ["10"], [], "answer",
     (1.2, ("Sorry, actually, what's the cutoff for a same day wire?", ["05"], [2], "answer"))),
    ("Can I change my wire instructions by email?", ["05"], [], "answer", None),
    ("What's the price of bitcoin today?", [], [], "refuse", None),
    ("Do you offer life insurance policies?", [], [], "dont_know", None),
    ("What's the minimum amount of money I need to open an account?", ["04"], [250_000, 25_000], "answer", None),
    ("The Starter one.", ["04"], [25_000], "answer", None),
    ("Is my money FDIC insured?", ["19"], [2_500_000], "answer", None),
    ("My mother passed away last year and I'm the executor of her trust. What documents do I need to open "
     "a trust account, and do you pay anything for referrals?", ["11", "17"], [], "answer", None),
    ("When will my RMD be processed if I send the form in November?", ["07"], [], "answer",
     (1.0, ("Okay thanks, that's all. Bye.", [], [], "goodbye"))),
    ("Five.", [], [], "rating", None),
]

from agent.grounding import unsupported as not_in, values  # noqa: E402


class SimSpeaker:
    """Plays agent audio in real time without a sound card; remembers what went out (for the echo)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.chunks: collections.deque = collections.deque()
        self.levels = collections.deque([0.0] * 8, maxlen=8)
        self.out = collections.deque([np.zeros(320, np.float32)] * 4, maxlen=4)  # last 80 ms at 16 kHz
        self.on_first_audio = None
        self.stopped_at = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        n, t_next = config.TTS_RATE // 50, time.perf_counter()
        while True:
            block = np.zeros(n, np.float32)
            with self.lock:
                got = 0
                while got < n and self.chunks:
                    c = self.chunks[0]
                    take = min(n - got, len(c))
                    block[got:got + take], got = c[:take], got + take
                    if take == len(c):
                        self.chunks.popleft()
                    else:
                        self.chunks[0] = c[take:]
                self.levels.append(float(np.sqrt(np.mean(block ** 2))) if got else 0.0)
                self.out.append(block[np.arange(0, n, 1.5).astype(int)][:320])
                cb = self.on_first_audio if got else None
                if cb:
                    self.on_first_audio = None
            if cb:
                cb(time.perf_counter())
            t_next += 0.02
            time.sleep(max(0.0, t_next - time.perf_counter()))

    def play(self, samples):
        with self.lock:
            self.chunks.append(samples.astype(np.float32))

    def stop(self):
        with self.lock:
            if self.chunks:
                self.stopped_at = time.perf_counter()
            self.chunks.clear()

    def is_active(self):
        with self.lock:
            return bool(self.chunks)

    def level(self):
        return max(self.levels)

    def echo(self):
        return self.out[0]                                  # 60 ms ago: speaker -> room -> mic delay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-llm", action="store_true")
    args = ap.parse_args()

    from agent.main import VoiceAgent
    from agent.stt import STT
    from agent.tts import TTS
    from agent.llm import MockLLM
    agent = VoiceAgent(text_mode=True, mock_llm=args.mock_llm, no_audio=True)
    if args.mock_llm:
        agent.llm = MockLLM(ttft_s=0.6)
    agent.index.rows = []                                   # measure the LLM, not saved answers
    agent.stt, agent.tts, agent.player = STT(), TTS(), SimSpeaker()
    agent._warm()
    kokoro = agent.tts.k
    rng = np.random.default_rng(7)

    def caller(text: str) -> np.ndarray:
        x, _ = kokoro.create(text, voice=CALLER_VOICE, speed=1.0, lang="en-us")
        return x[np.arange(0, len(x), 1.5).astype(int)].astype(np.float32) * CALLER_LEVEL   # 24 -> 16 kHz

    given: list[str] = []                                    # what the LLM was given, per call
    real_stream = agent.llm.stream

    def spy(history, msg, usage, stop=None):
        given.append(" ".join(m["content"] for m in history) + " " + msg)
        return real_stream(history, msg, usage, stop)
    agent.llm.stream = spy

    events: queue.Queue = queue.Queue()
    agent.emit = lambda kind, **d: events.put((time.perf_counter(), kind, d))
    jobs: queue.Queue = queue.Queue()
    agent.on_turn = jobs.put
    seg = agent.make_segmenter()
    threading.Thread(target=lambda: [agent.run_utterance(j[1], j[2], j[3]) for j in iter(jobs.get, None)],
                     daemon=True).start()

    mic_q: collections.deque = collections.deque()          # caller samples still to be "spoken"
    mic_lock = threading.Lock()

    def mic():
        t_next = time.perf_counter()
        while True:
            with mic_lock:
                take = [mic_q.popleft() for _ in range(min(320, len(mic_q)))]
            voice = np.zeros(320, np.float32)
            voice[:len(take)] = take
            frame = rng.normal(0, ROOM_RMS, 320).astype(np.float32) + voice + ECHO_GAIN * agent.player.echo()
            seg.feed(frame, time.perf_counter())
            t_next += 0.02
            time.sleep(max(0.0, t_next - time.perf_counter()))
    threading.Thread(target=mic, daemon=True).start()

    def speak(audio: np.ndarray) -> float:
        """Queue the caller's words into the mic; returns when their voice actually starts."""
        onset = int(np.argmax(np.abs(audio) > 0.02))
        with mic_lock:
            mic_q.extend(audio.tolist())
        return time.perf_counter() + onset / config.SAMPLE_RATE

    def wait_for(kind: str, cond=lambda d: True, timeout=45.0):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            try:
                _, k, d = events.get(timeout=0.2)
            except queue.Empty:
                continue
            if k == kind and cond(d):
                return d
        return None

    def grade(said, pages, figures, kind, d, n_given):
        answer = d["text"]
        seen = " ".join(given[n_given:]) + " " + said
        unsupported = not_in(answer, seen)
        heard = agent.lat.turns[-1]["question"] if agent.lat.turns else ""
        lat = agent.lat.turns[-1] if agent.lat.turns else {}
        checks = {"grounded": not unsupported} if d.get("usage") else {}
        if kind == "answer":
            checks["pages"] = all(any(s.startswith(p) for s in d["sources"]) for p in pages)
            checks["figures"] = all(f in values(answer) for f in figures)
            checks["not refused"] = not d["blocked"]
        elif kind == "refuse":
            checks["refused, 0 tokens"] = bool(d["blocked"]) and not d.get("usage")
        elif kind == "dont_know":
            checks["says it doesn't know"] = bool(d["blocked"]) or bool(DONT_KNOW.search(answer))
        elif kind in ("smalltalk", "goodbye"):
            checks[kind] = d["blocked"] in ("how_are_you", "greeting", "goodbye")
        elif kind == "rating":
            checks["rating saved"] = d["blocked"] == "rating" and d.get("ended")
        return {"said": said, "heard": heard, "answer": answer, "sources": [x[:2] for x in d["sources"]],
                "v2v": lat.get("v2v"), "ttft": lat.get("ttft"), "llm": bool(d.get("usage")),
                "unsupported": unsupported, "checks": checks, "ok": all(checks.values())}

    agent.start_call("SIM-001", "Scripted caller", channel="simulated mic")
    time.sleep(0.5)
    rows, barge = [], []
    t_start = time.perf_counter()
    for said, pages, figures, kind, cut in CALL:
        while not events.empty():
            events.get_nowait()
        n_given = len(given)
        speak(caller(said))
        if cut:
            after, (said2, pages2, figures2, kind2) = cut
            if wait_for("status", lambda d: d.get("state") == "speaking") is None:
                rows.append({"said": said, "ok": False, "checks": {"answered": False}})
                continue
            time.sleep(after)
            agent.player.stopped_at = None
            onset = speak(caller(said2))
            d = wait_for("done")
            stopped = agent.player.stopped_at
            ms = round((stopped - onset) * 1000) if stopped else None
            barge.append(ms)
            row = grade(said, pages, [], kind, d, n_given) if d else {"said": said, "ok": False, "checks": {}}
            row["checks"]["stopped < 300 ms"] = ms is not None and ms < 300
            row["checks"].pop("figures", None)
            row["barge_ms"] = ms
            row["ok"] = all(row["checks"].values())
            rows.append(row)
            n_given = len(given)
            d2 = wait_for("done")
            rows.append(grade(said2, pages2, figures2, kind2, d2, n_given) if d2 else
                        {"said": said2, "ok": False, "checks": {"answered": False}})
        else:
            d = wait_for("done")
            rows.append(grade(said, pages, figures, kind, d, n_given) if d else
                        {"said": said, "ok": False, "checks": {"answered": False}})
        time.sleep(0.8)
    report(rows, barge, agent, time.perf_counter() - t_start)


def report(rows, barge, agent, secs):
    print("\n" + "=" * 100)
    for i, r in enumerate(rows, 1):
        mark = "PASS" if r["ok"] else "FAIL"
        v2v = f"{r['v2v'] / 1000:.2f}s" if r.get("v2v") else "  -  "
        print(f"{mark} {i:>2}. {v2v}  {r['said'][:70]}")
        if r.get("heard") and r["heard"].lower().strip(" .?!") != r["said"].lower().strip(" .?!"):
            print(f"           heard: {r['heard'][:110]}")
        if r.get("answer"):
            print(f"           agent: {r['answer'][:150]}{'...' if len(r['answer']) > 150 else ''}")
        bad = [k for k, v in r.get("checks", {}).items() if not v]
        extra = f" | interrupted: audio stopped {r['barge_ms']} ms after the caller started" if "barge_ms" in r else ""
        print(f"           pages {','.join(r.get('sources', [])) or '-'}{extra}"
              + (f" | FAILED: {', '.join(bad)}" if bad else "")
              + (f" | numbers not in its sources: {r['unsupported']}" if r.get("unsupported") else ""))
    llm = [r["v2v"] for r in rows if r.get("llm") and r.get("v2v")]
    fixed = [r["v2v"] for r in rows if not r.get("llm") and r.get("v2v")]
    grounded = sum(1 for r in rows if r.get("checks", {}).get("grounded"))
    print("-" * 100)
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)} turns passed in {secs:.0f} s")
    if llm:
        print(f"fast:        V2V p50 {statistics.median(llm) / 1000:.2f} s for LLM answers (n={len(llm)}, max "
              f"{max(llm) / 1000:.2f} s); fixed replies p50 {statistics.median(fixed) / 1000:.2f} s" if fixed else "")
    print(f"never makes things up: {grounded}/{len(rows)} answers use only numbers from their sources")
    print(f"stops when interrupted: {barge} ms after the caller starts talking (target < 300)")
    print(agent.tokens.summary())
    out = ROOT / "logs" / f"eval-call-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(rows, indent=1, default=str))
    print(f"details: {out}")


if __name__ == "__main__":
    main()
