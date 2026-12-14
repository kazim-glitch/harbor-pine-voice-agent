"""Measure each component on this machine (no mic needed). Fills the 'measured' column of the
README latency table.  Run:  python scripts/bench.py  [--llm]   (--llm makes 5 short real LLM calls)

Also shows what warm-up buys (first call vs steady state) and what streaming buys (first clause
vs the whole answer), so "turn 1 is as fast as turn 10" is a measured claim, not a hope."""
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import config  # noqa: E402
from agent.retrieval import Retriever, format_context  # noqa: E402

ANSWER = ("For two million dollars, the annual advisory fee is sixteen thousand dollars, billed quarterly "
          "at four thousand dollars. That's from our 2026 fee schedule. Would you like the amount for "
          "a different balance?")


def timed(f):
    t = time.perf_counter()
    out = f()
    return (time.perf_counter() - t) * 1000, out


def ms(f, n=5):
    return statistics.median(timed(f)[0] for _ in range(n))


r = Retriever()
print(f"retrieval          {ms(lambda: r.search('what is your fee on 8 million dollars'), 200):8.2f} ms")

try:
    from agent.stt import STT
    stt = STT()
    audio = (np.random.randn(config.SAMPLE_RATE * 3) * 0.01).astype(np.float32)
    cold = timed(lambda: stt.transcribe(audio))[0]                # first call, no warm-up
    print(f"stt ({config.STT_MODEL}, 3 s)  {ms(lambda: stt.transcribe(audio)):8.1f} ms   (first call without warm-up: {cold:.0f} ms)")
except Exception as e:
    print("stt unavailable:", e)

try:
    from agent.tts import TTS
    tts = TTS()
    tts.CACHE_MAX = 0                          # time Kokoro itself, not the audio cache for fixed replies
    clause = "For eight million dollars,"
    cold = timed(lambda: tts.synth(clause))[0]
    warm = ms(lambda: tts.synth(clause))
    print(f"tts first clause   {warm:8.1f} ms   (first call without warm-up: {cold:.0f} ms)")
    whole, wav = timed(lambda: tts.synth(ANSWER))
    secs = len(wav) / config.TTS_RATE
    print(f"tts whole answer   {whole:8.1f} ms   for {secs:.1f} s of speech ({secs * 1000 / whole:.0f}x real time): "
          f"streaming by clause starts speaking {whole - warm:.0f} ms sooner")
except Exception as e:
    print("tts unavailable:", e)

try:
    import sounddevice as sd
    out = sd.query_devices(kind="output")
    print(f"speaker            {out['default_low_output_latency'] * 1000:8.1f} ms   output buffer of '{out['name']}' "
          f"(Bluetooth headphones add ~150-250 ms more, after our 'first audio' mark)")
except Exception as e:
    print("speaker unavailable:", e)

if "--llm" in sys.argv:
    from agent.llm import build_user_message, make_llm
    llm = make_llm()
    llm.warm()
    # as in the agent: models load (~5 s) and the greeting plays (~4 s) before the first question, so the
    # pre-started `claude` process is ready. (Asked after only 3 s, turn 1 measured 3.5 s instead of ~1.2 s.)
    time.sleep(10)
    msg = build_user_message("What are your fees?", format_context(r.search("fees")), [])
    ttfts, totals = [], []
    for _ in range(5):
        t, usage, first = time.perf_counter(), {}, None
        for _ in llm.stream([], msg, usage):
            first = first or (time.perf_counter() - t) * 1000
        ttfts.append(first)
        totals.append((time.perf_counter() - t) * 1000)
    if hasattr(llm, "close"):
        llm.close()
    print(f"llm ttft ({getattr(llm, 'label', llm.name)})  turn 1 {ttfts[0]:.0f} ms | "
          f"turns 2-5 median {statistics.median(ttfts[1:]):.0f} ms | whole answer median {statistics.median(totals):.0f} ms")
