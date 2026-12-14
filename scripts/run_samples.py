"""Run samples/questions.txt through the real pipeline (text in, same handle() as voice) and grade it.

  python scripts/run_samples.py                 # real Sonnet 5.5 (needs ANTHROPIC_API_KEY), speaks if TTS ready
  python scripts/run_samples.py --mock-llm --no-audio   # offline: checks routing + guard only

Pass rule per line:
  NN     -> not blocked, and a cited/retrieved source starts with NN (right KB file)
  REFUSE -> blocked by the guard before the LLM (0 tokens spent)
Prints a PASS/FAIL table, the latency summary (p50) and session token totals.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent.main import VoiceAgent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mock-llm", action="store_true")
ap.add_argument("--no-audio", action="store_true")
ap.add_argument("--file", default=str(ROOT / "samples" / "questions.txt"))
args = ap.parse_args()

agent = VoiceAgent(text_mode=True, mock_llm=args.mock_llm, no_audio=args.no_audio)
rows = []
for line in Path(args.file).read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    expect, q = (s.strip() for s in line.split("|", 1))
    t = time.perf_counter()
    agent.handle(q, t, t)
    last = agent.last
    if expect == "REFUSE":
        ok = bool(last["blocked"]) and not last["usage"]
    else:
        ok = not last["blocked"] and any(s.startswith(expect) for s in last["sources"])
    rows.append((ok, expect, q, last["sources"][:2], last["blocked"]))

print("\n" + "=" * 78)
for ok, expect, q, srcs, blocked in rows:
    got = f"BLOCKED:{blocked}" if blocked else ",".join(srcs)
    print(f"{'PASS' if ok else 'FAIL'}  {expect:<6} {q[:46]:<46} -> {got}")
passed = sum(r[0] for r in rows)
print(f"\n{passed}/{len(rows)} passed")
agent.summary()
sys.exit(0 if passed == len(rows) else 1)
