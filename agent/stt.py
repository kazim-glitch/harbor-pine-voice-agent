"""Speech-to-text: faster-whisper (CTranslate2, open source), int8 on CPU.

Whisper "hallucinates" on noise or speaker echo: it repeats words from its prompt ("W-9, HP-12,
wire cutoff") or loops a phrase ("I'm sorry, I'm sorry, I'm sorry"). So:
  - the prompt is one short natural sentence (no word list for it to parrot back),
  - one decoding pass at temperature 0 (the default fallback re-decodes up to 5 more times: 10 s turns),
  - segments Whisper itself scores as non-speech or low-confidence are dropped,
  - text that is only prompt words, or a phrase repeated 3+ times, is dropped / collapsed.
"""
import re

import numpy as np

from . import config

# Biases decoding toward the firm's vocabulary ("RMD", not "ready to do").
PROMPT = "A client calls Harbor and Pine Wealth about advisory fees, their RMD, a Roth conversion or a wire."
_PROMPT_WORDS = set(re.findall(r"[a-z0-9]+", PROMPT.lower()))

NO_SPEECH_PROB = 0.6        # Whisper's own "this was not speech" score
MIN_AVG_LOGPROB = -1.0      # below this the words are guesses
MAX_COMPRESSION = 2.4       # highly repetitive text = a decoding loop
TOKENS_PER_S = 5            # speech is ~3 words/s (~4 tokens/s): cap = 5/s, so a runaway loop stays short
MIN_TOKENS, MAX_TOKENS = 64, 224   # (a fixed 96 cut long questions off after ~20 s)


def max_tokens(seconds: float) -> int:
    return int(min(MAX_TOKENS, max(MIN_TOKENS, TOKENS_PER_S * seconds)))


def clean(segments) -> str:
    """Keep only segments that look like real speech, then drop prompt echoes and loops."""
    keep = []
    for s in segments:
        if s.no_speech_prob > NO_SPEECH_PROB and s.avg_logprob < -0.5:
            continue
        if s.avg_logprob < MIN_AVG_LOGPROB or s.compression_ratio > MAX_COMPRESSION:
            continue
        keep.append(s.text)
    text = " ".join("".join(keep).split())
    # "I'm sorry, I'm sorry, I'm sorry." -> "I'm sorry."
    text = re.sub(r"\b(.{3,40}?)(?:[,.!?]?\s+\1\b){2,}", r"\1", text, flags=re.I)
    words = re.findall(r"[a-z0-9]+", text.lower())
    if words and len(words) <= 8 and all(w in _PROMPT_WORDS for w in words) and len(set(words)) > 1:
        return ""                                        # the prompt read back, not the caller
    return text


# Words a sentence doesn't end on: "what is your", "the minimum to open a"
DANGLING = set("""a an the to of for in on at with and or but my your our their his her its is are was were be
what whats how when where who which why can could would should will do does did if about from than that this
i im we you me not""".split())
# Words a caller says before the real question ("...over to you. First." / "Sorry, actually,"):
# the turn is not over, even when Whisper put a full stop after them.
LEAD_INS = set("first firstly second secondly third also actually sorry so well um uh er hmm oh plus next "
               "then wait".split())


def sounds_finished(text: str) -> bool:
    """Does an early transcript (taken 200 ms into a pause) sound like a whole sentence? Whisper
    punctuates complete sentences ("What's the advisory fee?") and leaves cut-off ones bare
    ("What is your"). Used to keep the turn open a little longer instead of answering half a question."""
    t = text.strip()
    if not t:
        return True                                      # nothing intelligible: don't hold the turn open
    if t.endswith(("...", "\u2026", ",", "-")):
        return False
    words = re.findall(r"[a-z']+", t.lower())
    if words and words[-1].replace("'", "") in DANGLING:
        return False
    if words and words[-1] in LEAD_INS and t[-1] != "?":
        return False
    return t[-1] in ".?!"


class STT:
    def __init__(self):
        import logging
        from faster_whisper import WhisperModel
        logging.getLogger("faster_whisper").setLevel(logging.ERROR)
        try:
            import ctranslate2
            ctranslate2.set_log_level(logging.ERROR)     # hide the "try device=mps" tip
        except Exception:
            pass
        # 2 workers: a live caption can run while the turn's own transcript is decoded, without queueing
        self.model = WhisperModel(config.STT_MODEL, device="cpu", compute_type=config.STT_COMPUTE, num_workers=2)

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio.astype(np.float32), language="en", beam_size=1, vad_filter=False,
            temperature=0.0, condition_on_previous_text=False, without_timestamps=True,
            initial_prompt=PROMPT, max_new_tokens=max_tokens(len(audio) / config.SAMPLE_RATE))
        return clean(segments)

    def warm(self) -> None:
        """Both workers, at once: a live caption may run on the second one during the first turn."""
        from concurrent.futures import ThreadPoolExecutor
        silence = np.zeros(config.SAMPLE_RATE // 2, dtype=np.float32)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(self.transcribe, [silence, silence]))
