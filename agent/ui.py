"""Local web UI: one HTML page + Python's built-in HTTP server (no frameworks).

The browser is only the remote control and the screen. Audio stays in Python: the mic is read
with sounddevice and answers play through the Mac's speakers, exactly as in terminal mode.

  hold-to-talk  the page sends /api/ptt/down and /api/ptt/up. The mic is recorded only while the
                button (or Space) is held, so the agent can never hear itself, and releasing the
                button IS the end of speech: no 400 ms silence wait. Pressing while the agent is
                talking stops it at once (barge-in).
  hands-free    the energy VAD + echo-aware barge-in from audio.py, as in terminal mode.
Either way, talking again before any of the answer has played stops that answer and joins your
words together (VoiceAgent.speech_started), and live captions show what was heard so far.

Live updates reach the page over Server-Sent Events (/events).
Run: python -m agent.main --ui   then open http://127.0.0.1:8765
"""
import collections
import json
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import config
from .calls import summarize
from .dialog import SAMPLES, SUGGESTED

PAGE = Path(__file__).with_name("ui.html")
DASHBOARD = Path(__file__).with_name("dashboard.html")
PTT_PREROLL_FRAMES = 5      # 100 ms kept from just before the press (people start talking as they press)
PTT_TAIL_MS = 80            # keep recording this long after release so the last syllable isn't clipped
LEVEL_EVERY = 3             # send a mic level to the page every 3 frames (60 ms)


class Bus:
    """Fan-out of JSON events to every open page."""

    def __init__(self):
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def emit(self, kind: str, **data) -> None:
        msg = json.dumps({"type": kind, **data})
        with self.lock:
            for q in self.clients:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass


class MicRouter:
    """Sits between MicStream and the agent: hold-to-talk recording or hands-free segmenting."""

    def __init__(self, app: "App"):
        self.app = app
        self.mode = "ptt"
        self.frame_len = config.SAMPLE_RATE * config.FRAME_MS // 1000
        self.preroll: collections.deque = collections.deque(maxlen=PTT_PREROLL_FRAMES)
        self.rec: list[np.ndarray] | None = None
        self.release_t: float | None = None
        self.lock = threading.Lock()
        self.n = 0
        self.seg = app.agent.make_segmenter()
        self.caption_every = config.PARTIAL_EVERY_MS // config.FRAME_MS

    def press(self) -> None:
        agent = self.app.agent
        if agent.agent_speaking() and agent.audible:
            agent.barge_in()                           # hold-to-talk interrupts the agent immediately
        agent.speech_started()                         # nothing heard yet: that answer is dropped
        with self.lock:
            self.rec, self.release_t = list(self.preroll), None
        self.app.bus.emit("status", state="recording")

    def release(self) -> None:
        with self.lock:
            if self.rec is not None and self.release_t is None:
                self.release_t = time.perf_counter()

    def feed(self, frame: np.ndarray, t: float) -> None:
        self.n += 1
        if self.n % LEVEL_EVERY == 0:
            self.app.bus.emit("level", rms=round(float(np.sqrt(np.mean(frame * frame))), 4))
        if self.mode == "auto":
            self.seg.feed(frame, t)
            return
        done = None
        with self.lock:
            self.preroll.append(frame)
            if self.rec is not None:
                if self.release_t is None or t <= self.release_t + PTT_TAIL_MS / 1000:
                    self.rec.append(frame)
                    if self.release_t is None and len(self.rec) % self.caption_every == 0:
                        self.app.agent.caption(0, np.concatenate(self.rec))      # live caption while held
                else:
                    done, self.rec = (np.concatenate(self.rec), self.release_t), None
        if done:
            audio, t_release = done
            if len(audio) < config.SAMPLE_RATE * config.VAD_MIN_UTTERANCE_MS / 1000:
                self.app.bus.emit("status", state="idle", hint="Hold the button while you talk")
            else:
                self.app.jobs.put(("audio", audio, t_release,               # t0 = the moment you let go
                                   {"handsfree": False, "starts": self.app.agent.speech_starts}))


class App:
    def __init__(self, agent, mic: bool):
        self.agent = agent
        self.bus = Bus()
        self.jobs: queue.Queue = queue.Queue()
        self.call_active = False
        self.transcript: list[dict] = []               # replayed to a page that (re)connects mid-call
        agent.emit = self.emit
        agent.on_turn = self.jobs.put                  # hands-free utterances join the same job queue
        self.router = None
        if mic and agent.stt is not None:
            from .audio import MicStream
            self.router = MicRouter(self)
            self.mic_stream = MicStream(self.router)
            self.mic_stream.start()
        threading.Thread(target=self._worker, daemon=True).start()
        agent.start_watchdog()                         # call limits: time, silence (agent.watch_once)

    def emit(self, kind: str, **data) -> None:
        if kind == "superseded" and self.transcript and self.transcript[-1]["type"] == "user":
            self.transcript = self.transcript[:-1]     # that half-sentence is joined with the next one
        if kind == "user" or kind == "done" or (kind == "agent" and data.get("final")):
            self.transcript = (self.transcript + [{"type": kind, **data}])[-80:]
        self.bus.emit(kind, **data)

    def state(self) -> dict:
        a = self.agent
        return {"type": "hello", "llm": a.llm_label(), "effort": config.LLM_EFFORT,
                "mic": self.router is not None,
                "mic_name": self.mic_stream.name if self.router else None, "mode": self.router.mode if self.router else "text",
                "call_active": self.call_active, "suggested": SUGGESTED, "stats": a.stats(),
                "samples": [{"topic": tp, "q": q, "a": ans} for tp, q, ans, _ in SAMPLES],
                "transcript": self.transcript if self.call_active else []}

    def _worker(self):
        """One turn at a time, in order: the agent never talks over itself."""
        while True:
            job = self.jobs.get()
            try:
                kind = job[0]
                if kind == "open":
                    self.agent.start_call(job[1], job[2], channel="web", phone=job[3])
                elif kind == "end":
                    self.agent.end_call(job[1])
                elif not self.call_active:
                    continue                             # no call: nothing reaches the LLM
                elif kind == "say":
                    self.agent.say(job[1])
                elif kind == "hangup":
                    self.agent.hang_up(job[1], job[2])
                    self.call_active = False
                elif kind == "text":
                    t = time.perf_counter()
                    self.agent.handle(job[1], t, t)
                elif kind == "audio":
                    _, audio, t_eos, meta = job
                    self.agent.run_utterance(audio, t_eos, meta)
                if self.agent.last.get("ended"):
                    self.call_active = False
            except Exception as e:                       # keep serving the page whatever happens
                self.bus.emit("error", message=f"{type(e).__name__}: {e}")
                self.bus.emit("status", state="idle")

    # ---- API ------------------------------------------------------------------------
    def api(self, path: str, body: dict) -> dict:
        if path == "/api/call/start":
            if self.agent.agent_speaking():
                self.agent.barge_in()
            self.call_active = True
            self.transcript = []
            self.jobs.put(("open", str(body.get("caller_id") or "")[:60], str(body.get("caller_name") or "")[:60],
                           str(body.get("caller_phone") or "")[:30]))
        elif path == "/api/call/end":
            if self.agent.agent_speaking():
                self.agent.barge_in()
            self.call_active = False
            self.bus.emit("status", state="ended")
            self.bus.emit("ended", stats=self.agent.stats())
            self.jobs.put(("end", "caller ended the call"))
        elif path == "/api/callback":                   # the team marks a callback done (or reopens it)
            cb_id, status = str(body.get("callback_id", ""))[:40], body.get("status")
            if not cb_id or status not in ("open", "done"):
                return {"ok": False}
            self.agent.calls.update_callback(cb_id, status, str(body.get("note") or ""))
            self.bus.emit("callback_update", callback_id=cb_id, status=status)
        elif path == "/api/feedback":
            rating = body.get("rating")
            rating = int(rating) if str(rating).isdigit() and 1 <= int(rating) <= 5 else None
            call_id = str(body.get("call_id", ""))[:40]
            if call_id and (rating or body.get("comment")):
                self.agent.rate(call_id, rating, str(body.get("comment") or ""), via="page")
        elif path == "/api/ask":
            text = str(body.get("text", "")).strip()[:400]
            if text:
                if self.agent.agent_speaking():
                    self.agent.barge_in()
                self.jobs.put(("text", text))
        elif path == "/api/ptt/down" and self.router:
            self.router.press()
        elif path == "/api/ptt/up" and self.router:
            self.router.release()
        elif path == "/api/stop":
            if self.agent.agent_speaking():
                self.agent.barge_in()
        elif path == "/api/mode" and self.router:
            self.router.mode = "auto" if body.get("mode") == "auto" else "ptt"
            self.bus.emit("mode", mode=self.router.mode)
        else:
            return {"ok": False}
        return {"ok": True}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):                     # keep the terminal for the agent's own lines
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path in ("/dashboard", "/dashboard.html"):
                self._send(200, DASHBOARD.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/calls":
                cur = app.agent.calls.current
                live = {**cur, "summary": summarize(cur["turns"])} if cur else None
                body = {"calls": app.agent.calls.load(), "callbacks": app.agent.calls.load_callbacks(),
                        "live": live, "target_ms": 2000,
                        "llm": app.agent.llm_label(),
                        "history_budget": config.HISTORY_TOKEN_BUDGET}
                self._send(200, json.dumps(body, default=str).encode(), "application/json")
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                q = app.bus.subscribe()
                try:
                    self.wfile.write(f"data: {json.dumps(app.state())}\n\n".encode())
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15)
                            self.wfile.write(f"data: {msg}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    app.bus.unsubscribe(q)
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            res = app.api(self.path, body if isinstance(body, dict) else {})
            self._send(200 if res["ok"] else 404, json.dumps(res).encode(), "application/json")

    return Handler


def start_server(agent, port: int = 8765, mic: bool = True):
    """Start serving in a background thread; returns (server, app). Used by serve() and the tests."""
    app = App(agent, mic)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))   # localhost only
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, app


def serve(agent, port: int = 8765, mic: bool = True, open_browser: bool = True) -> None:
    server, _ = start_server(agent, port, mic)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"[ui] open {url}  (hold the button or Space to talk; Ctrl-C here to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    finally:
        server.shutdown()
