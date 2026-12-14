"""Text-to-speech (Kokoro-82M via kokoro-onnx, open source) + the clause splitter that lets
speech start on the first clause instead of waiting for the full reply."""
import re

import numpy as np

from . import config

# Sentence end: . ! ? ; : followed by whitespace (so "$1.5M" and "3.10%" never split).
_HARD = re.compile(r"[.!?;:](?=\s)")
# Comma followed by whitespace (so "$52,000" never splits).
_SOFT = re.compile(r",(?=\s)")


class ClauseSplitter:
    def __init__(self, min_chars: int = config.CLAUSE_MIN_CHARS, first_min_chars: int = config.FIRST_CLAUSE_MIN_CHARS):
        self.buf = ""
        self.min_chars = min_chars
        self.first_min = first_min_chars          # the first clause may be short: it decides time to first audio
        self.said = 0

    def push(self, text: str) -> list[str]:
        self.buf += text
        out = []
        while True:
            m = _HARD.search(self.buf)
            if not m:
                need = self.first_min if self.said == 0 else self.min_chars
                m = next((s for s in _SOFT.finditer(self.buf) if s.end() >= need), None)
            if not m:
                break
            clause, self.buf = self.buf[:m.end()].strip(), self.buf[m.end():]
            if clause:
                out.append(clause)
                self.said += 1
        return out

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


def speakable(text: str) -> str:
    """Small fixes so TTS reads money/percent naturally."""
    text = re.sub(r"\$(\d[\d,]*(?:\.\d+)?)\s*[Mm]\b", r"\1 million dollars", text)
    text = re.sub(r"\$(\d[\d,]*(?:\.\d+)?)\s*[Kk]\b", r"\1 thousand dollars", text)
    text = text.replace("%", " percent").replace("&", "and")
    return re.sub(r"[*_#`]", "", text)


class TTS:
    """Kokoro with an in-memory audio cache: a clause said before (fixed replies, replayed answers)
    plays at once instead of being synthesized again (~0.2 s per clause on the M4)."""
    CACHE_MAX = 400                                       # clauses (~100 KB each)

    def __init__(self):
        import collections
        import threading
        from kokoro_onnx import Kokoro
        self.k = Kokoro(str(config.TTS_MODEL), str(config.TTS_VOICES))
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.lock = threading.Lock()

    def synth(self, text: str) -> np.ndarray:
        key = speakable(text)
        with self.lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache.move_to_end(key)
                return hit
        samples, sr = self.k.create(key, voice=config.TTS_VOICE, speed=config.TTS_SPEED, lang="en-us")
        assert sr == config.TTS_RATE, sr
        audio = samples.astype(np.float32)
        with self.lock:
            self.cache[key] = audio
            while len(self.cache) > self.CACHE_MAX:
                self.cache.popitem(last=False)
        return audio

    def warm(self, lines: list[str] = ()) -> None:
        """First call compiles the ONNX graph (1.6 s cold -> 0.2 s warm). Then the fixed lines are
        synthesized in the background, clause by clause exactly as they will be spoken."""
        import threading
        self.synth("Hello.")

        def prepare():
            for line in lines:
                splitter = ClauseSplitter()
                for clause in splitter.push(line + " ") + splitter.flush():
                    self.synth(clause)
        threading.Thread(target=prepare, daemon=True).start()


class NullTTS:
    """Text mode: prints clauses, returns a tiny silent buffer so the pipeline still runs."""

    def synth(self, text: str) -> np.ndarray:
        print(f"  ♪ {speakable(text)}")
        return np.zeros(240, dtype=np.float32)

    def warm(self, lines: list[str] = ()) -> None:
        pass
