"""Every tunable knob in one place. Change values here, not in the modules."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """KEY=VALUE lines from .env (git-ignored) into the environment; real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = re.split(r"\s+#", v, 1)[0].strip().strip('"').strip("'")   # drop inline comments
            if k.strip() and v and not v.endswith("..."):          # skip the .env.example placeholders
                os.environ.setdefault(k.strip(), v)


_load_dotenv()
KB_DIR = ROOT / "kb"
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"

# --- LLM (runtime) -----------------------------------------------------------
# Runtime ALWAYS uses Sonnet 5.5 at low effort: fastest TTFT for short, grounded answers.
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
LLM_EFFORT = os.getenv("LLM_EFFORT", "low")
LLM_MAX_TOKENS = 260          # a spoken answer is 1-3 sentences (4 for a 3-part question); cap keeps worst case short

# --- Audio / VAD (hand-written energy detector, no VAD library) --------------
SAMPLE_RATE = 16_000          # mic rate expected by Whisper
MIC_DEVICE = os.getenv("MIC_DEVICE", "auto")   # auto: avoid Bluetooth headset mics; or part of a device name
FRAME_MS = 20                 # analysis frame
VAD_START_RATIO = 3.0         # speech if RMS > noise_floor * ratio
VAD_MIN_RMS = 0.012           # absolute floor so silence-in-a-quiet-room isn't "speech"
VAD_START_FRAMES = 3          # 60 ms of speech to open an utterance
VAD_CONTINUE_RATIO = 2.0      # once speaking, stay "in speech" down to noise_floor * this (hysteresis:
                              # soft syllables and trailing words don't end the turn)
VAD_HANGOVER_MS = 400         # silence needed to close an utterance (counts toward V2V)
VAD_LONG_HANGOVER_MS = 1000   # ...up to this long while the early transcript sounds unfinished ("what is your")
PARTIAL_EVERY_MS = 700        # live caption + retrieval on the words so far, this often while the caller talks
CHUNK_MIN_MS = 2000           # long questions: words before a pause are transcribed once and kept ("final")
                              # if at least this much speech came before it; the end only re-does the tail
EARLY_STT_MS = 200            # start STT speculatively after this much silence (hides STT in hangover)
VAD_MIN_UTTERANCE_MS = 250    # ignore clicks/coughs shorter than this
BARGE_IN_ECHO_MARGIN = 1.5    # while agent speaks: mic must beat the predicted echo by this factor.
                              # Tuned on long answers with a wobbling echo (±20% drift, ±15% jitter): no false
                              # stops; a voice 1.5x the echo at the mic stops audio in <= 280 ms.
ECHO_GAIN_INIT = 0.3          # starting guess for speaker->mic leakage; learned within ~200 ms
ECHO_GAIN_MAX = 3.0
ECHO_WINDOW_S = 2.0           # hands-free: a transcript can only be our own echo this soon after we spoke
ECHO_CALIB_FRAMES = 10        # first 200 ms of each answer: learn the echo, no barge-in yet
BARGE_IN_FRAMES = 6           # 6 voiced frames (120 ms) ...
BARGE_IN_WINDOW = 8           # ...within the last 8 (160 ms) while the agent speaks => stop audio
ECHO_TRACK_FRAMES = 50        # echo estimate from the last 1 s of agent-only frames (follows volume drift)
ECHO_SMOOTH_FRAMES = 8        # mic peak over 160 ms while the agent speaks: same window as the speaker level
ECHO_PERCENTILE = 75          # echo estimate = this percentile of agent-only ratios (murmurs below it don't move it)

# --- STT ---------------------------------------------------------------------
STT_MODEL = os.getenv("STT_MODEL", "base.en")   # "tiny.en" is faster, less accurate on numbers
STT_COMPUTE = "int8"

# --- TTS (Kokoro-82M via kokoro-onnx) ----------------------------------------
TTS_MODEL = MODEL_DIR / "kokoro-v1.0.int8.onnx"
TTS_VOICES = MODEL_DIR / "voices-v1.0.bin"
TTS_VOICE = os.getenv("TTS_VOICE", "af_heart")
TTS_SPEED = 1.1
TTS_RATE = 24_000
CLAUSE_MIN_CHARS = 24         # flush on "," only after this many chars
FIRST_CLAUSE_MIN_CHARS = 10   # ...but the first clause ("For a managed account,") goes to TTS sooner

# ---- call limits: no call keeps the LLM busy forever. Each ends with a fixed line (0 tokens). ----
# Measured: a 15-turn scripted call took ~4 min and ~1,700 tokens per LLM answer.
CALL_MAX_S = 600              # 10 minutes per call
CALL_WARN_S = 60              # "about a minute left", said once when the caller is quiet
CALL_MAX_LLM_TURNS = 30       # LLM answers per call
CALL_MAX_TOKENS = 60_000      # all tokens (input + cache + output) per call, ~35 answers
IDLE_CHECK_S = 30             # caller silent this long: "Are you still there?"
IDLE_HANGUP_S = 60            # ...and this long: end the call

# --- Retrieval / memory ------------------------------------------------------
TOP_K = 3
MAX_CONTEXT_PAGES = 5         # multi-part questions: each part's best page joins the top-3 for the whole
SUPERSEDED_PENALTY = 0.2      # score multiplier for superseded docs (2025 fees)
HISTORY_TOKEN_BUDGET = 600    # measured exchange ~54 tokens: the last 6-11 exchanges (see agent/memory.py)
CACHE_SIMILARITY = 0.8        # Jaccard threshold for answer-index reuse
ANSWER_INDEX = DATA_DIR / "answer_index.jsonl"
