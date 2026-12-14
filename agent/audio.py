"""Mic capture, a hand-written energy VAD, and an interruptible speaker.

No VAD library: speech = frame RMS above an adaptive noise floor. ~30 lines, no model,
<0.1 ms per 20 ms frame.

Barge-in on laptop speakers: while the agent talks, the mic also hears the agent. We know what we
are playing, so the Player reports its recent output level and the Segmenter learns how much of it
leaks into the mic (echo_gain). The user is "speaking over" the agent when the mic is clearly louder
than that predicted echo. The noise floor is frozen while the agent talks, so echo can't raise it.
Headphones still work best (echo_gain then stays near 0 and barge-in is most sensitive).
"""
import collections
import queue
import threading
import time

import numpy as np

from . import config


class EnergyVAD:
    def __init__(self):
        self.noise = 0.005                      # running noise-floor estimate (RMS)

    def rms(self, frame: np.ndarray) -> float:
        return float(np.sqrt(np.mean(frame * frame)) + 1e-9)

    def is_speech(self, frame: np.ndarray, ratio: float = config.VAD_START_RATIO,
                  floor: float = 0.0, adapt: bool = True) -> bool:
        r = self.rms(frame)
        speech = r > max(self.noise * ratio, config.VAD_MIN_RMS, floor)
        if not speech and adapt:                # adapt the floor only on non-speech frames
            self.noise = 0.95 * self.noise + 0.05 * r
        return speech


class Segmenter:
    """Turns a stream of 20 ms frames into utterances. Calls on_barge_in() if the user starts
    talking while the agent is speaking, and on_utterance(utt_id, voiced, audio, t_end_of_speech, cuts)
    at end of speech.

    Long questions are cut into chunks at the caller's own pauses: on_pause(utt_id, voiced, start, audio)
    hands over the words since the last cut; when the caller goes on talking after a pause and at least
    CHUNK_MIN_MS came before it, that pause becomes a cut, so those words are transcribed once, final,
    while the caller is still talking ("cuts" = frame index where each chunk starts)."""

    def __init__(self, on_utterance, on_barge_in, agent_speaking, on_pause=None, play_level=None,
                 on_speech_start=None, on_partial=None):
        self.vad = EnergyVAD()
        self.on_speech_start = on_speech_start               # the caller started talking (any time)
        self.on_partial = on_partial                         # (utt_id, audio so far) every PARTIAL_EVERY_MS
        self.partial_every = config.PARTIAL_EVERY_MS // config.FRAME_MS
        self.partial_at = 0
        self.verdicts: dict = {}                             # (utt_id, voiced) -> early transcript sounds finished?
        self.long_hang = config.VAD_LONG_HANGOVER_MS // config.FRAME_MS
        self.chunk_min = config.CHUNK_MIN_MS // config.FRAME_MS
        self.cuts = [0]                                      # frames where a final chunk of words starts
        self.pending_cut = None                              # end of the words before the current pause
        self.play_level = play_level or (lambda: 0.0)       # recent speaker output RMS
        self.echo_gain = config.ECHO_GAIN_INIT              # mic RMS / speaker RMS while only the agent talks
        self.calib = 0                                      # frames of echo learned in this answer
        # Echo estimate = median of recent agent-only (mic / speaker) ratios. A median doesn't creep up
        # when the caller murmurs below the trigger, so a long answer stays as interruptible as a short one.
        self.gains: collections.deque = collections.deque(maxlen=config.ECHO_TRACK_FRAMES)
        self.mic_e: collections.deque = collections.deque(maxlen=config.ECHO_SMOOTH_FRAMES)   # mic energy, 80 ms
        self.recent: collections.deque = collections.deque(maxlen=config.BARGE_IN_WINDOW)     # voiced flags
        self.on_utterance, self.on_barge_in, self.agent_speaking = on_utterance, on_barge_in, agent_speaking
        self.on_pause = on_pause                             # early-STT hook (speculative)
        self.early = config.EARLY_STT_MS // config.FRAME_MS
        self.utt_id = 0                                      # which utterance
        self.voiced = 0                                      # voiced frames so far in it
        frame_len = config.SAMPLE_RATE * config.FRAME_MS // 1000
        self.preroll = collections.deque(maxlen=10)          # 200 ms kept before speech onset
        self.buf: list[np.ndarray] = []
        self.in_speech = False
        self.run = 0                                         # consecutive speech frames
        self.silence_frames = 0
        self.hang = config.VAD_HANGOVER_MS // config.FRAME_MS
        self.t_last_voiced = 0.0
        self.frame_len = frame_len

    def set_verdict(self, utt_id: int, voiced: int, finished: bool) -> None:
        """Called when the transcript taken at a pause is back: does it sound like a whole sentence?"""
        self.verdicts[(utt_id, voiced)] = finished

    def feed(self, frame: np.ndarray, t: float) -> None:
        speaking = self.agent_speaking()
        # hysteresis: a word has to be clearly louder than the room to START an utterance, but once
        # the caller is talking, quieter frames (soft syllables, a trailing "...account") still count
        ratio = config.VAD_CONTINUE_RATIO if self.in_speech else config.VAD_START_RATIO
        if speaking:
            play = self.play_level()
            self.mic_e.append(self.vad.rms(frame))
            # mic peak over the same 160 ms the speaker level covers; 2nd loudest frame, so one click can't count
            mic = sorted(self.mic_e)[-2] if len(self.mic_e) > 1 else self.mic_e[0]
            if play > config.VAD_MIN_RMS and self.calib < config.ECHO_CALIB_FRAMES:
                # first 200 ms of each answer: learn how loud our own voice is at the mic
                if self.calib == 0:
                    self.gains.clear()
                self.gains.append(mic / play)
                self.echo_gain = min(config.ECHO_GAIN_MAX, float(np.percentile(self.gains, config.ECHO_PERCENTILE)))
                self.calib += 1
                voiced = False
            else:
                echo = self.echo_gain * play                # what the mic should hear from our own voice
                voiced = mic > max(self.vad.noise * ratio, config.VAD_MIN_RMS, echo * config.BARGE_IN_ECHO_MARGIN)
                if not voiced and play > config.VAD_MIN_RMS:  # agent-only frame: keep tracking (percentile)
                    self.gains.append(mic / play)
                    self.echo_gain = min(config.ECHO_GAIN_MAX, float(np.percentile(self.gains, config.ECHO_PERCENTILE)))
            self.recent.append(voiced)
        else:
            self.calib = 0
            self.mic_e.clear()
            self.recent.clear()
            voiced = self.vad.is_speech(frame, ratio, adapt=not self.in_speech)   # floor learns from the room only
        if not self.in_speech:
            self.preroll.append(frame)
            self.run = self.run + 1 if voiced else 0
            if speaking:                                 # over our own voice: 6 of the last 8 frames, so one
                hit = voiced and sum(self.recent) >= config.BARGE_IN_FRAMES   # dip doesn't restart the count
            else:
                hit = self.run >= config.VAD_START_FRAMES
            if hit:
                if speaking:
                    self.on_barge_in()                      # stop audio now, then keep listening
                self.in_speech, self.buf, self.silence_frames = True, list(self.preroll), 0
                self.t_last_voiced = t
                self.utt_id += 1
                self.voiced = self.run
                self.partial_at = 0
                self.cuts, self.pending_cut = [0], None
                if self.on_speech_start:
                    self.on_speech_start()
            return
        self.buf.append(frame)
        if voiced:
            self.silence_frames, self.t_last_voiced = 0, t
            self.voiced += 1
            if self.pending_cut is not None:             # talking again after a pause
                if self.pending_cut - self.cuts[-1] >= self.chunk_min:
                    self.cuts.append(self.pending_cut)   # the words before that pause are final
                self.pending_cut = None
            if self.on_partial and len(self.buf) - self.partial_at >= self.partial_every:
                self.partial_at = len(self.buf)          # live caption of the words since the last cut
                start = self.cuts[-1]
                self.on_partial(self.utt_id, np.concatenate(self.buf[start:]), start)
        else:
            self.silence_frames += 1
            if self.on_pause and self.silence_frames == self.early:
                # user paused: transcribe the words since the last cut now; reused if they stay
                # silent until the hangover ends, kept as a final chunk if they go on talking
                start, self.pending_cut = self.cuts[-1], len(self.buf)
                self.on_pause(self.utt_id, self.voiced, start, np.concatenate(self.buf[start:]))
            if self.silence_frames >= self.hang:
                finished = self.verdicts.get((self.utt_id, self.voiced))
                if self.on_pause and finished is not True and self.silence_frames < self.long_hang:
                    return       # early transcript not back yet, or it stops mid-sentence: keep listening
                self.verdicts.clear()
                self.in_speech, self.run = False, 0
                audio = np.concatenate(self.buf)
                self.buf = []
                self.preroll.clear()
                if len(audio) >= config.SAMPLE_RATE * config.VAD_MIN_UTTERANCE_MS / 1000:
                    # t0 = end of the last voiced frame, so the hangover is counted in V2V
                    self.on_utterance(self.utt_id, self.voiced, audio, self.t_last_voiced, list(self.cuts))


BUILT_IN = ("macbook", "built-in", "imac", "studio display")


def pick_input_device(pref: str | None = None, devices=None, default_index=None):
    """Which microphone to record from. Returns (device index or None for the system default,
    name, why). 'auto': if the default mic is a Bluetooth headset (AirPods etc.), use the built-in
    mic instead. A headset mic runs in phone mode (8-16 kHz, compressed), Whisper mis-hears it
    badly, and it also drops the headset's playback quality. Any other value picks by name."""
    import sounddevice as sd
    pref = pref or config.MIC_DEVICE
    devices = list(devices if devices is not None else sd.query_devices())
    if default_index is None:
        default_index = sd.default.device[0]
    inputs = [(i, d) for i, d in enumerate(devices) if d["max_input_channels"] > 0]
    default = devices[default_index] if default_index is not None and default_index >= 0 else None
    if pref not in ("auto", "default"):
        for i, d in inputs:
            if pref.lower() in d["name"].lower():
                return i, d["name"], "chosen with --mic"
        raise ValueError(f"no microphone matching {pref!r}; have: {[d['name'] for _, d in inputs]}")
    if pref == "auto" and default is not None and default["default_samplerate"] <= 16000:
        for i, d in inputs:
            if any(b in d["name"].lower() for b in BUILT_IN) and d["default_samplerate"] >= 44100:
                return i, d["name"], (f"default mic '{default['name']}' is a headset in phone mode "
                                      f"({default['default_samplerate'] / 1000:.0f} kHz); using the built-in mic")
    return None, default["name"] if default else "system default", "system default"


class MicStream:
    """sounddevice input; the callback only copies frames into a queue (never blocks)."""

    def __init__(self, segmenter: Segmenter):
        import sounddevice as sd
        self.seg = segmenter
        self.q: queue.Queue = queue.Queue()
        self.device, self.name, why = pick_input_device()
        print(f"[mic] {self.name} ({why})")
        self.stream = sd.InputStream(device=self.device, samplerate=config.SAMPLE_RATE, channels=1,
                                     dtype="float32", blocksize=segmenter.frame_len, callback=self._cb)
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _cb(self, indata, frames, t, status):
        self.q.put((indata[:, 0].copy(), time.perf_counter()))

    def _loop(self):
        while True:
            frame, t = self.q.get()
            self.seg.feed(frame, t)

    def start(self):
        self._thread.start()
        self.stream.start()


class Player:
    """Speaker output with instant stop. The output callback runs every 20 ms and checks a flag,
    so barge-in silences audio within one block (+ device buffer, typically < 50 ms)."""

    def __init__(self, rate: int = config.TTS_RATE):
        import sounddevice as sd
        self.rate = rate
        self.lock = threading.Lock()
        self.chunks: collections.deque = collections.deque()
        self.pos = 0
        self.on_first_audio = None              # callback(t) set per turn
        self.levels: collections.deque = collections.deque([0.0] * 8, maxlen=8)   # last 160 ms of output RMS
        self.stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32",
                                      blocksize=rate * 20 // 1000, callback=self._cb, latency="low")
        self.stream.start()

    def _cb(self, outdata, frames, t, status):
        out = outdata[:, 0]
        out.fill(0)
        n = 0
        with self.lock:
            while n < frames and self.chunks:
                c = self.chunks[0]
                take = min(frames - n, len(c) - self.pos)
                out[n:n + take] = c[self.pos:self.pos + take]
                n += take
                self.pos += take
                if self.pos >= len(c):
                    self.chunks.popleft()
                    self.pos = 0
            self.levels.append(float(np.sqrt(np.mean(out * out))) if n else 0.0)
            cb = self.on_first_audio if n else None
            if cb:
                self.on_first_audio = None
        if cb:
            cb(time.perf_counter())

    def play(self, samples: np.ndarray) -> None:
        with self.lock:
            self.chunks.append(samples.astype(np.float32))

    def stop(self) -> None:
        with self.lock:
            self.chunks.clear()
            self.pos = 0

    def is_active(self) -> bool:
        with self.lock:
            return bool(self.chunks)

    def level(self) -> float:
        """Loudest output block in the last 160 ms: covers the speaker->mic delay."""
        return max(self.levels)


class NullPlayer:
    """No speaker (text mode / CI): 'plays' instantly so timings still flow."""

    def __init__(self):
        self.on_first_audio = None

    def play(self, samples) -> None:
        cb, self.on_first_audio = self.on_first_audio, None
        if cb:
            cb(time.perf_counter())

    def stop(self) -> None:
        pass

    def is_active(self) -> bool:
        return False

    def level(self) -> float:
        return 0.0
