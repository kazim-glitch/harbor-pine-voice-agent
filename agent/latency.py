"""Per-turn latency logging for a voice agent (stdlib only, Python 3.10+)."""

import json
import os
import statistics
import time

# Ordered mark names for one turn.
STEPS = ["end_of_speech", "transcript", "retrieval", "llm_first_token", "first_audio"]

SUMMARY_KEYS = ["stt", "retrieval", "ttft", "tts_first_audio", "v2v"]


def _delta_ms(marks: dict, a: str, b: str) -> float | None:
    # Milliseconds from mark a to mark b, or None if either mark is missing.
    if a in marks and b in marks:
        return round((marks[b] - marks[a]) * 1000.0, 1)
    return None


class TurnTimer:
    def __init__(self, turn_id: int, t_end_of_speech: float | None = None):
        self.turn_id = turn_id
        self.marks: dict[str, float] = {}
        if t_end_of_speech is not None:
            self.mark("end_of_speech", t_end_of_speech)

    def mark(self, name: str, t: float | None = None) -> None:
        # Keep only the first mark recorded for each name.
        if name in self.marks:
            return
        self.marks[name] = time.perf_counter() if t is None else t

    def deltas_ms(self) -> dict:
        m = self.marks
        # TTS starts from the LLM's first token, or from retrieval on a cache hit.
        tts_start = "llm_first_token" if "llm_first_token" in m else "retrieval"
        return {
            "stt": _delta_ms(m, "end_of_speech", "transcript"),
            "retrieval": _delta_ms(m, "transcript", "retrieval"),
            "ttft": _delta_ms(m, "retrieval", "llm_first_token"),
            "tts_first_audio": _delta_ms(m, tts_start, "first_audio"),
            "v2v": _delta_ms(m, "end_of_speech", "first_audio"),
        }

    @property
    def v2v_ms(self) -> float | None:
        return self.deltas_ms()["v2v"]

    def line(self) -> str:
        d = self.deltas_ms()

        def fmt(v: float | None) -> str:
            return "-" if v is None else f"{v:.1f}ms"

        return (
            f"[turn {self.turn_id}] stt {fmt(d['stt'])} | retrieval {fmt(d['retrieval'])} | "
            f"ttft {fmt(d['ttft'])} | tts {fmt(d['tts_first_audio'])} | V2V {fmt(d['v2v'])}"
        )


class LatencyLog:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.turns: list[dict] = []

    def add(self, timer: TurnTimer, extra: dict | None = None) -> None:
        record = {"turn": timer.turn_id, **timer.deltas_ms(), **(extra or {})}
        self.turns.append(record)
        # One JSON object per line, appended.
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(timer.line())

    def _values(self, key: str) -> list[float]:
        return [r[key] for r in self.turns if r.get(key) is not None]

    def p50(self, key: str = "v2v") -> float | None:
        vals = self._values(key)
        return round(statistics.median(vals), 1) if vals else None

    def p95(self, key: str = "v2v") -> float | None:
        # Nearest-rank: smallest value with at least 95% of samples at or below it.
        vals = sorted(self._values(key))
        if not vals:
            return None
        rank = -(-95 * len(vals) // 100)  # ceil(0.95 * n) without floats
        return round(vals[rank - 1], 1)

    def summary(self) -> str:
        def fmt(v: float | None) -> str:
            return "-" if v is None else f"{v:.1f}"

        lines = [f"Latency summary ({len(self.turns)} turns)", f"{'metric':<18}{'p50 ms':>10}{'p95 ms':>10}"]
        for key in SUMMARY_KEYS:
            lines.append(f"{key:<18}{fmt(self.p50(key)):>10}{fmt(self.p95(key)):>10}")
        lines.append(f"Voice-to-voice p50: {fmt(self.p50('v2v'))} ms")
        return "\n".join(lines)
