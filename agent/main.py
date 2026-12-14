"""Orchestrator: mic -> VAD -> STT -> retrieval (+fee maths) -> streaming LLM -> clause TTS -> speaker.

Threads: mic callback -> segmenter thread -> turn worker -> TTS worker -> audio callback.
Run:  python -m agent.main --ui          (web page: hold to talk, hands-free toggle, latency panel)
      python -m agent.main               (terminal, hands-free voice)
      python -m agent.main --text        (type questions; speaks if TTS models exist)
      python -m agent.main --text --mock-llm --no-audio   (fully offline smoke test)
"""
import argparse
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from . import config
from .audio import NullPlayer
from . import callbacks as cbk
from .calls import CallLog, default_path
from .dialog import IDLE_BYE, LIMIT_BYE, NOT_RATED, RATE_ASK, RATED, STILL_THERE, TIME_WARNING, opening
from .grounding import parse_rating, unsupported
from .guard import REFUSAL, REPLIES, UNCLEAR_TYPED, Guard
from .fees import fee_fact, is_fee_question, parse_amounts, wants_2025
from .latency import LatencyLog, TurnTimer
from .llm import MockLLM, TokenMeter, build_user_message, make_llm, stream_until_cancelled
from .memory import AnswerIndex, History, is_followup
from .retrieval import Retriever, format_context, tokenize
from .tts import ClauseSplitter, NullTTS


TROUBLE = "Sorry, I'm having trouble right now. I can connect you with our team."


class VoiceAgent:
    def __init__(self, text_mode: bool, mock_llm: bool, no_audio: bool):
        t = time.perf_counter()
        self.retriever = Retriever()
        self.guard = Guard(self.retriever)
        self.history = History()
        self.llm = make_llm(mock_llm)
        self.last, self.last_answer = {}, ""          # last_answer: what "say that again" repeats
        self.emit = lambda kind, **data: None          # UI hook: the web page sets this to push live events
        self.last_spoken = ""                          # the agent's last words: used to spot its own echo
        self.spoke_until = 0.0                         # when the speaker last went quiet
        # any MockLLM run (--mock-llm or the no-API-key fallback) gets its own index,
        # so canned answers are never replayed in a real session
        is_mock = isinstance(self.llm, MockLLM)
        idx_path = config.DATA_DIR / "answer_index.mock.jsonl" if is_mock else config.ANSWER_INDEX
        # key = KB + prompt/model version: a new prompt or model never replays old answers
        self.index = AnswerIndex(idx_path, kb_hash=f"{self.retriever.kb_hash}-{self.llm.version}")
        self.tokens = TokenMeter()
        self.calls = CallLog(default_path(is_mock))     # one record per call, per caller (+ their rating)
        self.awaiting_rating = False
        self._heard_printed = ""
        self.last_activity = time.perf_counter()        # caller spoke / agent answered (silence timer)
        self.nudged = self.warned = False               # "are you still there?" / "a minute left" said
        self.hanging_up = None                          # call_id the watchdog is ending
        self.awaiting_phone = None                      # callback waiting for the caller's number
        self.call_phone = None                          # number given during this call
        self._turn_callback = None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.lat = LatencyLog(str(config.LOG_DIR / f"latency-{stamp}.jsonl"))

        self.stt = None
        if not text_mode:
            from .stt import STT
            self.stt = STT()
        # voice turns (hands-free and hold-to-talk)
        self.stt_pool = ThreadPoolExecutor(max_workers=1)      # transcripts a turn waits for (pause + final)
        self.caption_pool = ThreadPoolExecutor(max_workers=1)  # live captions while the caller talks
        self.captioning = False
        self.spec: dict = {}            # (utt_id, start) -> (voiced, future): words from a cut to a pause
        self.seg = None
        self.prefetched = None          # (query, hits): retrieval already run on a partial transcript
        self.speech_starts = 0          # utterances the caller has started so far
        self.turn = None                # the voice turn being transcribed / answered
        self.audible = False            # has the current turn's answer started playing?
        self.carry: list = []           # words from turns the caller talked over before hearing anything
        self.tts, self.player = NullTTS(), NullPlayer()
        if not no_audio:
            try:
                from .audio import Player
                from .tts import TTS
                self.tts, self.player = TTS(), Player()
            except Exception as e:   # missing models or no audio device
                print(f"[tts] falling back to text output: {e}")

        self.cancel = threading.Event()
        self.busy = False
        self.turn_id = 0
        self.tts_q: queue.Queue = queue.Queue()
        self.utt_q: queue.Queue = queue.Queue()
        self.on_turn = self.utt_q.put    # where finished utterances go (the web UI uses its own job queue)
        threading.Thread(target=self._tts_worker, daemon=True).start()
        self._warm()
        print(f"[ready] loaded in {time.perf_counter() - t:.1f}s | LLM {self.llm_label()} "
              f"| history budget {config.HISTORY_TOKEN_BUDGET} tokens")

    # ---- warm-up: so turn 1 is as fast as turn 10 --------------------------------
    def _warm(self):
        from datetime import datetime as dt
        from . import guard
        self.retriever.search("warm up fees")
        fixed = list(guard.REPLIES.values()) + [guard.REFUSAL, guard.UNCLEAR_TYPED, TROUBLE,
                                                RATE_ASK, RATED, NOT_RATED, LIMIT_BYE, TIME_WARNING,
                                                STILL_THERE, IDLE_BYE] + \
            [opening(dt(2026, 1, 1, h)) for h in (9, 14, 19)]
        self.tts.warm(fixed)                             # fixed replies: pre-synthesized in the background
        self.llm.warm()
        if self.stt:
            self.stt.warm()

    # ---- barge-in -------------------------------------------------------------
    def llm_label(self) -> str:
        return getattr(self.llm, "label", self.llm.name)

    def llm_model(self) -> str:
        """The model answering right now (after a fallback, the back-up's)."""
        b = getattr(self.llm, "active", self.llm)
        return f"{getattr(b, 'model', '') or config.LLM_MODEL} via {b.name}"

    def agent_speaking(self) -> bool:
        return self.busy or self.player.is_active()

    def barge_in(self):
        t = time.perf_counter()
        self.cancel.set()                    # stops LLM streaming and pending TTS
        self.player.stop()                   # clears the speaker buffer right now
        while not self.tts_q.empty():
            try:
                self.tts_q.get_nowait()
                self.tts_q.task_done()
            except queue.Empty:
                break
        self.emit("barge_in")
        print(f"\n[barge-in] audio cleared {1000 * (time.perf_counter() - t):.1f} ms after detection "
              f"({config.BARGE_IN_FRAMES * config.FRAME_MS} ms of speech) - listening")

    # ---- TTS worker -----------------------------------------------------------
    def _tts_worker(self):
        while True:
            cancel, clause = self.tts_q.get()
            try:
                if not cancel.is_set():
                    audio = self.tts.synth(clause)
                    if not cancel.is_set():
                        self.player.play(audio)
            finally:
                self.tts_q.task_done()

    # ---- fixed lines the agent says unprompted (opening) -------------------------
    def say(self, text: str) -> bool:
        """Speak a fixed line, interruptible like any answer. Returns True if it was interrupted."""
        self.cancel = cancel = threading.Event()
        self.busy = True
        self.emit("status", state="speaking")
        self.emit("agent", text=text, final=True)
        self.last_spoken = text
        splitter = ClauseSplitter()
        for c in splitter.push(text + " ") + splitter.flush():
            self.tts_q.put((cancel, c))
        self.tts_q.join()
        while self.player.is_active() and not cancel.is_set():
            time.sleep(0.02)
        self.spoke_until = time.perf_counter()
        self.busy = False
        print(f"[agent] {text}")
        self.emit("status", state="idle")
        return cancel.is_set()

    def start_call(self, caller_id: str | None = None, caller_name: str | None = None,
                   channel: str = "voice", phone: str | None = None) -> None:
        """A new call for one caller: fresh history, a new call record, the opening line."""
        self.end_call("new call")
        call = self.calls.start(caller_id, caller_name, channel, phone)
        self.awaiting_phone, self.call_phone = None, call["caller"].get("phone")
        self.history = History()
        self.last, self.last_answer = {}, ""
        self.awaiting_rating = False
        who = call["caller"]
        print(f"\n[call {call['call_id']}] {who['name']} (id {who['id']}"
              f"{', phone ' + who['phone'] if who.get('phone') else ''}) via {channel}")
        self.emit("call", call_id=call["call_id"], caller=who)
        self.nudged = self.warned = False
        self.say(opening(name=caller_name))
        self.last_activity = time.perf_counter()

    # ---- call limits: time, LLM answers, tokens, silence (all end with a fixed line, 0 tokens) ----
    def over_limit(self) -> str | None:
        """Why this call may not use the LLM any more, or None."""
        c = self.calls.current
        if c is None:
            return None
        if time.time() - c["started"] >= config.CALL_MAX_S:
            return f"call time limit ({config.CALL_MAX_S // 60} min)"
        used = [t["usage"] for t in c["turns"] if t.get("usage")]
        if len(used) >= config.CALL_MAX_LLM_TURNS:
            return f"LLM answer limit ({config.CALL_MAX_LLM_TURNS} per call)"
        tokens = sum(u.get(k, 0) or 0 for u in used for k in
                     ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"))
        if tokens >= config.CALL_MAX_TOKENS:
            return f"token limit ({config.CALL_MAX_TOKENS:,} per call)"
        return None

    def watch_once(self):
        """One check of the call clock (the watchdog runs it every second). Returns a job for the turn
        queue - ("say", line) or ("hangup", reason, line) - or None. Never interrupts the caller or the agent."""
        c = self.calls.current
        if c is None or self.busy or self.player.is_active() or self.turn is not None \
                or (self.seg is not None and self.seg.in_speech) or self.hanging_up == c["call_id"]:
            return None
        quiet = time.perf_counter() - self.last_activity
        left = config.CALL_MAX_S - (time.time() - c["started"])
        if left <= 0:
            self.hanging_up = c["call_id"]
            return ("hangup", f"call time limit ({config.CALL_MAX_S // 60} min)", LIMIT_BYE)
        if quiet >= config.IDLE_HANGUP_S:
            self.hanging_up = c["call_id"]
            return ("hangup", f"no speech for {config.IDLE_HANGUP_S} s", IDLE_BYE)
        if quiet >= config.IDLE_CHECK_S and not self.nudged:
            self.nudged = True
            return ("say", STILL_THERE)
        if left <= config.CALL_WARN_S and not self.warned and quiet >= 2:
            self.warned = True
            return ("say", TIME_WARNING)
        return None

    def start_watchdog(self) -> None:
        def run():
            while True:
                time.sleep(1.0)
                job = self.watch_once()
                if job:
                    print(f"\n[limit] {job[1] if job[0] == 'hangup' else 'caller quiet / time running out'}")
                    self.on_turn(job)
        threading.Thread(target=run, daemon=True).start()

    def hang_up(self, reason: str, line: str) -> None:
        """End the call from our side: say the line, save the call."""
        if self.calls.current is None:
            return
        self.say(line)
        self.emit("ended", stats=self.stats(), reason=reason)
        self.emit("status", state="ended")
        self.end_call(reason, keep_empty=True)

    def end_call(self, reason: str = "ended", keep_empty: bool = False) -> dict | None:
        """Save the call (turns, latency, tokens, number checks) under its caller."""
        call = self.calls.end(reason, keep_empty)
        if call:
            s, t = call["summary"], call["summary"]["tokens"]
            p50 = f"{s['p50_v2v'] / 1000:.2f} s" if s["p50_v2v"] else "-"
            print(f"[call {call['call_id']}] ended ({reason}) | {s['turns']} turns, {s['llm_turns']} to the LLM | "
                  f"V2V p50 {p50} | tokens {t['total']:,} (in {t['input_tokens']:,}, cache read "
                  f"{t['cache_read_input_tokens']:,}, cache write {t['cache_creation_input_tokens']:,}, out "
                  f"{t['output_tokens']:,}) | numbers not in sources: {s['unsupported_numbers']}")
            self.emit("call_saved", call_id=call["call_id"], caller=call["caller"], summary=s,
                      rating=call.get("rating"))
        return call

    # ---- callbacks: the caller wants a person; the team sees them on /dashboard ----------------
    SMALL_TALK = ("greeting", "how_are_you", "thanks", "ack", "goodbye", "rating", "callback", "repeat")

    def _callback_request(self, text: str) -> dict:
        """What the team needs to know: the topic, the caller's words and what the agent last said.
        "...about moving my IRA" is its own topic; "...about that" / a bare "yes" points back to the
        caller's last real question in this call (refused or not)."""
        import re
        about = re.search(r"\babout\s+(.+)", text, re.I)
        own_topic = about and not re.fullmatch(r"\W*(that|it|this|them|those|this one)\W*", about.group(1), re.I)
        earlier = [t["question"] for t in (self.calls.current or {}).get("turns", [])
                   if t.get("blocked") not in self.SMALL_TALK]
        topic = text if own_topic or not earlier else earlier[-1]
        return {"reason": topic, "request": text, "agent_said": (self.last_spoken or "")[:300]}

    def _file_callback(self, pending: dict, phone: str | None) -> dict:
        call = self.calls.current
        caller = dict(call["caller"]) if call else {"id": "guest", "name": "guest"}
        if phone:
            self.call_phone = caller["phone"] = phone
        cb = self.calls.add_callback({"call_id": call["call_id"] if call else None, "caller": caller,
                                      "phone": phone or caller.get("phone"), **pending})
        self._turn_callback = cb["callback_id"]
        print(f"[callback] queued for {caller['name']} (id {caller['id']}) | phone {cb['phone'] or '-'} "
              f"| about: {cb['reason'][:80]!r}")
        self.emit("callback", callback=cb)
        return cb

    def _callback_reply(self, kind: str, text: str, filed: dict | None) -> str:
        if kind == "request":
            if self.call_phone:
                return cbk.confirm(self._file_callback(self._callback_request(text), self.call_phone)["phone"])
            self.awaiting_phone = self._callback_request(text)
            return cbk.ASK_PHONE
        if filed and filed.get("phone"):                            # kind == "phone": the number arrived
            return cbk.confirm(filed["phone"])
        guest = not self.calls.current or self.calls.current["caller"]["id"] == "guest"
        return cbk.NO_PHONE_GUEST if guest else cbk.NO_PHONE_ACCOUNT

    def rate(self, call_id: str, rating: int | None, comment: str = "", via: str = "page") -> None:
        self.calls.feedback(call_id, rating, comment, via)
        print(f"[call {call_id}] caller rating: {rating if rating else '-'}/5"
              f"{f' | {comment!r}' if comment else ''} (via {via})")

    def is_echo(self, text: str, t_eos: float | None = None) -> bool:
        """Hands-free on laptop speakers: a transcript that is mostly the agent's own last words,
        heard while it was talking or within ECHO_WINDOW_S after. A caller re-asking later is not echo."""
        if t_eos is not None and not self.agent_speaking() and t_eos - self.spoke_until > config.ECHO_WINDOW_S:
            return False
        import re
        # plain words, common ones kept: "Are you still there?" is all common words, and still our echo
        words = lambda x: re.findall(r"[a-z0-9']+", x.lower().replace("-", " "))    # "same-day" ~ "same day"
        said, heard = set(words(self.last_spoken)), words(text)
        if len(heard) < 3 or not said:
            return False
        share = sum(t in said for t in heard) / len(heard)
        return share == 1.0 if len(heard) <= 5 else share >= 0.7      # short: every word must be ours

    def stats(self) -> dict:
        return {"turns": len(self.lat.turns), "p50_v2v": self.lat.p50("v2v"), "p95_v2v": self.lat.p95("v2v"),
                "tokens": self.tokens.totals()}

    # ---- one turn -------------------------------------------------------------
    def handle(self, text: str, t_eos: float, t_transcript: float, spoken: bool = False,
               cancel: threading.Event | None = None, turn: dict | None = None):
        """One turn. spoken=True when the text came from the microphone (it may be mis-heard).
        turn: the voice turn, marked superseded if the caller talks again before hearing the answer."""
        self.turn_id += 1
        timer = TurnTimer(self.turn_id, t_eos)
        timer.mark("transcript", t_transcript)
        self.cancel = cancel = cancel or threading.Event()
        self.busy = True
        stt_ms = f" (transcript {1000 * (t_transcript - t_eos):.0f} ms after you stopped)" if spoken else ""
        print(f"\n[you] {text}{stt_ms}")
        self._heard_printed = ""
        self.emit("user", text=text)
        self.emit("status", state="thinking")

        follow = is_followup(text, self.history)
        rating = parse_rating(text) if self.awaiting_rating else None
        rated = self.awaiting_rating and (rating is not None or len(text.split()) <= 4
                                          or self.guard.small_talk(text) in ("goodbye", "thanks", "ack"))
        self.awaiting_rating = False
        self._turn_callback, cb_kind, cb_filed = None, None, None
        if self.awaiting_phone is not None and not rated:             # we asked for their number
            pending, self.awaiting_phone = self.awaiting_phone, None
            phone = cbk.parse_phone(text)
            if phone or len(text.split()) <= 4 or cbk.NO.search(text):
                cb_kind, cb_filed = "phone", self._file_callback(pending, phone)
            else:
                self._file_callback(pending, None)                   # they moved on: file it, answer them
        elif not rated and cbk.wants_callback(text, self.last_spoken):
            cb_kind = "request"
        talk = "rating" if rated else "callback" if cb_kind else self.guard.small_talk(text)   # fixed replies, no LLM
        limit = None if rated else self.over_limit()
        if limit:
            talk = "call_limit"                  # time / answers / tokens used up: fixed goodbye, never the LLM
        if talk in ("greeting", "ack") and follow:
            talk = None          # "tell me about this" / "yes" after an answer: a follow-up for the LLM
        blocked = talk or self.guard.check(text, follow)  # off-topic / web / injection: never hits the LLM
        follow = follow and not blocked                  # "bye" / "five" answer our question but aren't follow-ups
        cached = None if (follow or blocked) else self.index.lookup(text)
        query = f"{self.history.last_user()} {text}" if follow else text  # "and for $8M?" -> fee query
        pre = self.prefetched                            # retrieval already run on a partial transcript
        hits = pre[1] if pre and pre[0] == query else self.retriever.search_parts(query)
        self.prefetched = None
        facts = []
        amounts = parse_amounts(text)
        if amounts and (is_fee_question(query) or any(c.source.startswith("03-fees") for _, c in hits)):
            year = 2025 if wants_2025(query) else 2026
            facts = [fee_fact(a, year) for a in amounts[:3]]
        if spoken and blocked == "not_in_kb" and self.last.get("blocked") != "unclear":
            # Spoken words with nothing about this firm in them are usually a mis-hearing, not an
            # off-topic question: ask the caller to repeat first. A second miss in a row gets the refusal.
            blocked = "unclear"
        timer.mark("retrieval")
        sources = [c.source for _, c in hits]
        route = (f"fixed reply ({blocked})" if blocked else "saved answer" if cached else
                 f"LLM {self.llm_model()}")
        print(f"[route] {route} | pages {', '.join(s.split('.')[0] for s in sources[:5]) or '-'}"
              f"{' | follow-up of: ' + repr(self.history.last_user()) if follow and not blocked else ''}"
              + ''.join(f"\n[fees] {f}" for f in facts))

        def first_audio(t):
            self.audible = True
            timer.mark("first_audio", t)
            self.emit("status", state="speaking")
        self.player.on_first_audio = first_audio
        splitter, answer, usage, bad = ClauseSplitter(), "", {}, []
        if blocked:
            if talk == "repeat":
                answer = self.last_answer or REPLIES["greeting"]
            elif blocked == "rating":
                answer = RATED if rating else NOT_RATED
            elif blocked == "call_limit":
                answer = LIMIT_BYE
            elif blocked == "callback":
                answer = self._callback_reply(cb_kind, text, cb_filed)
            elif blocked == "goodbye":
                answer = RATE_ASK                            # one question before the call ends
            elif blocked == "unclear" and not spoken:
                answer = UNCLEAR_TYPED
            else:
                answer = REPLIES.get(blocked, REFUSAL)
            sources = []
            print(f"[agent] {answer}")
            self.emit("agent", text=answer, final=False)
            for c in splitter.push(answer + " ") + splitter.flush():
                self.tts_q.put((cancel, c))
        elif cached:
            answer, sources = cached["answer"], cached["sources"]
            print(f"[agent] {answer}")
            self.emit("agent", text=answer, final=False)
            for c in splitter.push(answer + " ") + splitter.flush():
                self.tts_q.put((cancel, c))
        else:
            msg = build_user_message(text, format_context(hits), facts, spoken=spoken)
            history = self.history.messages()
            try:
                for delta in stream_until_cancelled(lambda: self.llm.stream(history, msg, usage, cancel), cancel):
                    if not answer:
                        timer.mark("llm_first_token")
                        print(f"[llm] first token {1000 * (time.perf_counter() - t_eos):.0f} ms after you "
                              f"stopped\n[agent] ", end="", flush=True)
                    print(delta, end="", flush=True)                       # the answer, as it streams
                    answer += delta
                    self.emit("agent", text=answer, final=False)
                    for c in splitter.push(delta):
                        self.tts_q.put((cancel, c))
            except Exception as e:
                print(f"\n[llm error] {e}")
                self.emit("error", message=str(e))
                answer = TROUBLE
                self.emit("agent", text=answer, final=False)
            print()
            for c in splitter.flush():
                self.tts_q.put((cancel, c))
            if usage:
                self.tokens.add(usage)
            given = msg + " " + " ".join(m["content"] for m in history)
            bad = unsupported(answer, given + " " + text)          # numbers it said that it wasn't given

        self.last_spoken = answer
        self.tts_q.join()                                   # all clauses synthesized
        while self.player.is_active() and not cancel.is_set():
            time.sleep(0.02)
        self.spoke_until = time.perf_counter()                                # wait for playback to finish
        interrupted = cancel.is_set()
        self.busy = False
        if turn is not None and turn.get("superseded"):
            # the caller kept talking before hearing a word of this answer: they weren't finished.
            # Drop it (no history, index or latency row) and put their words in front of the next ones.
            self.carry.append(text)
            print(f"[you kept talking] holding \"{text}\" to join with what you say next")
            self.emit("superseded", text=text)
            self.emit("status", state="idle")
            return

        lat = timer.deltas_ms()
        ended = blocked in ("rating", "call_limit")
        self.last_activity = time.perf_counter()
        self.last = {"answer": answer.strip(), "sources": sources, "blocked": blocked, "ended": ended,
                     "cache_hit": bool(cached), "followup": follow, "usage": usage, "unsupported": bad}
        self.lat.add(timer, {"question": text, "followup": follow, "cache_hit": bool(cached), "blocked": blocked,
                             "interrupted": interrupted, "sources": sources, "usage": usage, "unsupported": bad})
        self.calls.add_turn({"t": time.time(), "question": text, "answer": answer.strip(), "spoken": spoken,
                             "sources": sources, "blocked": blocked, "followup": follow, "cache_hit": bool(cached),
                             "interrupted": interrupted, "latency": lat, "usage": usage, "unsupported": bad,
                             "history_tokens": self.history.tokens(), "callback_id": self._turn_callback})
        v2v = "-" if lat.get("v2v") is None else f"{lat['v2v'] / 1000:.2f} s"
        tok = ""
        if usage:
            tok = (f" | tokens in {usage.get('input_tokens', 0):,} + cache read "
                   f"{usage.get('cache_read_input_tokens', 0):,} + cache write "
                   f"{usage.get('cache_creation_input_tokens', 0):,}, out {usage.get('output_tokens', 0)}"
                   f"{' (estimated)' if usage.get('estimated') else ''}")
        print(f"[done] V2V {v2v}{tok} | history {self.history.tokens()}/{config.HISTORY_TOKEN_BUDGET}"
              f"{' | INTERRUPTED' if interrupted else ''}"
              f"{f' | numbers not in its sources: {bad}' if bad else (' | numbers checked' if usage else '')}")
        self.emit("done", text=answer.strip(), sources=sources, blocked=blocked or None, followup=follow,
                  callback=self._turn_callback,
                  cache_hit=bool(cached), interrupted=interrupted, latency=lat, usage=usage, unsupported=bad,
                  ended=ended, reason=limit, rating_ask=(blocked == "goodbye"), stats=self.stats())
        self.emit("status", state="ended" if ended else "idle")
        if blocked == "goodbye":
            self.awaiting_rating = True
        if ended:
            if rating:
                self.rate(self.calls.current["call_id"], rating, text, via="voice")
            self.end_call(limit or "caller said goodbye")
        if blocked:
            if talk != "repeat" and blocked in ("out_of_scope", "not_in_kb", "too_long", "callback"):
                self.last_answer = answer.strip()
            return                                       # refusals and small talk stay out of history and the index
        self.last_answer = answer.strip()
        self.history.add(text, answer.strip() + (" [interrupted]" if interrupted else ""))
        if not interrupted and answer.strip():
            self.index.add(text, answer.strip(), sources, standalone=not follow)

    # ---- voice turns: shared by hands-free (terminal + web) and hold-to-talk -------------
    def make_segmenter(self):
        """The hands-free endpointer, wired to this agent."""
        from .audio import Segmenter
        self.seg = Segmenter(on_utterance=self._utterance_done, on_barge_in=self.barge_in,
                             agent_speaking=self.agent_speaking, on_pause=self._on_pause,
                             play_level=self.player.level, on_speech_start=self.speech_started,
                             on_partial=self.caption)
        return self.seg

    def speech_started(self) -> None:
        """The caller started talking (VAD onset, or the talk button pressed). If they haven't heard
        any of the current answer yet - it is still being transcribed or thought about - they weren't
        done: stop that turn now; its words are joined with what they say next."""
        self.speech_starts += 1
        self.last_activity = time.perf_counter()
        self.nudged = False
        turn = self.turn
        if turn is not None and not self.audible:
            turn["superseded"] = True
            turn["cancel"].set()

    def _on_pause(self, utt_id: int, voiced: int, start: int, audio) -> None:
        """200 ms into a pause: transcribe the words since the last cut now (hidden in the hangover).
        The result decides whether the sentence sounds finished; if the caller goes on talking, these
        words are already final, so a long question is transcribed piece by piece while it is spoken,
        and retrieval runs on each piece before the caller is done."""
        from .stt import sounds_finished
        fut = self.stt_pool.submit(self.stt.transcribe, audio)
        self.spec[(utt_id, start)] = (voiced, fut)
        seg = self.seg

        def done(f):
            text = "" if f.exception() else f.result()
            if seg is not None:
                seg.set_verdict(utt_id, voiced, sounds_finished(text))
            heard = self._heard_so_far(utt_id, start, text)
            if heard:
                self.prefetch(heard, final=True)
        fut.add_done_callback(done)

    def _heard_so_far(self, utt_id: int, start: int, tail: str) -> str:
        """Final chunks already transcribed before `start` + the words after it."""
        done = [f.result() for (u, s), (_, f) in sorted(self.spec.items())
                if u == utt_id and s < start and f.done() and not f.exception()]
        return self.join_heard(done + [tail])

    def _utterance_done(self, utt_id: int, voiced: int, audio, t_eos: float, cuts: list[int]) -> None:
        """End of speech: one transcript job per chunk. Final chunks and an up-to-date last pause are
        reused (already transcribed); only words with no transcript yet are left to do."""
        n = self.seg.frame_len if self.seg is not None else config.SAMPLE_RATE * config.FRAME_MS // 1000
        chunks = []
        for i, start in enumerate(cuts):
            hit = self.spec.pop((utt_id, start), None)
            last = i == len(cuts) - 1
            if hit and (not last or hit[0] == voiced):
                chunks.append(hit[1])                                          # transcript (future)
            else:
                piece = audio[start * n: None if last else cuts[i + 1] * n]       # still to transcribe
                if len(cuts) == 1 or len(piece) >= config.SAMPLE_RATE // 10:
                    chunks.append(piece)
        for key in [k for k in self.spec if k[0] == utt_id]:
            self.spec.pop(key)                                                 # stale pauses
        self.on_turn(("audio", audio, t_eos, {"handsfree": True, "chunks": chunks,
                                              "starts": self.speech_starts}))

    def caption(self, utt_id: int, audio, start: int = 0) -> None:
        """While the caller is still talking: transcribe the words since the last cut (a second Whisper
        worker, so the turn's own transcript never queues behind it), run retrieval, show both."""
        if self.captioning or self.stt is None:
            return
        self.captioning = True

        def job():
            try:
                text = self.stt.transcribe(audio)
                heard = self._heard_so_far(utt_id, start, text) if utt_id else text
                if heard:
                    self.prefetch(heard)
            finally:
                self.captioning = False
        self.caption_pool.submit(job)

    def prefetch(self, text: str, final: bool = False) -> None:
        """Retrieval on a partial transcript, before the caller has finished: each part of a long
        question finds its page as soon as it is heard. handle() reuses the hits when the final query
        is the same; the pages found so far are shown live under the caption."""
        heard = self.join_heard([c for c in self.carry if isinstance(c, str)] + [text])
        query = f"{self.history.last_user()} {heard}" if is_followup(heard, self.history) else heard
        hits = self.retriever.search_parts(query)
        self.prefetched = (query, hits)
        self.emit("hearing", text=heard, sources=[c.source for _, c in hits], final=final)
        if heard != self._heard_printed:
            self._heard_printed = heard
            print(f"[hearing{' · pause' if final else ''}] \"{heard}\" -> "
                  f"{', '.join(c.source[:2] for _, c in hits) or '-'}", flush=True)

    def _chunks_text(self, chunks: list) -> str:
        """Join the transcripts of an utterance's chunks (waiting only for the ones still running)."""
        texts = []
        for c in chunks:
            texts.append(c.result() if hasattr(c, "result") else self.stt_pool.submit(self.stt.transcribe, c).result())
        return self.join_heard(texts)

    @staticmethod
    def join_heard(parts: list) -> str:
        """'What's the minimum' + 'To open a managed account.' -> one sentence."""
        out = ""
        for p in (x.strip() for x in parts):
            if not p:
                continue
            if out and out[-1] not in ".?!" and p[:1].isupper() and not p.startswith(("I ", "I'")):
                p = p[0].lower() + p[1:]
            out = f"{out} {p}" if out else p
        return out

    def run_utterance(self, audio, t_eos: float, meta: dict | None = None) -> None:
        """Transcribe one finished utterance and answer it. meta: handsfree, the transcript taken at
        the pause (future), and how many utterances had started when this one ended (starts)."""
        meta = meta or {}
        handsfree = meta.get("handsfree", False)
        chunks = meta.get("chunks") or [audio]
        if self.speech_starts > meta.get("starts", self.speech_starts):
            # the caller was already talking again before we began on this one: they weren't done
            self.carry.append(self._chunks_text(chunks))
            return
        cancel = threading.Event()
        turn = {"superseded": False, "cancel": cancel}
        self.turn, self.audible = turn, False
        try:
            self.emit("status", state="transcribing")
            text = self._chunks_text(chunks)
            if handsfree and len(text) >= 2 and self.is_echo(text, t_eos):
                text = ""                                  # the agent hearing itself on the speakers
            earlier = [c if isinstance(c, str) else c.result() for c in self.carry]
            self.carry = []
            text = self.join_heard(earlier + [text])
            t1 = time.perf_counter()
            if turn["superseded"]:                         # they started again while we transcribed
                self.carry.append(text)
                self.emit("status", state="idle")
                return
            if len(text) < 2:
                self.emit("status", state="idle", hint="Sorry, I didn't catch that")
                return
            self.handle(text, t_eos, t1, spoken=True, cancel=cancel, turn=turn)
        finally:
            self.turn = None

    # ---- loops ----------------------------------------------------------------
    def run_voice(self):
        from .audio import MicStream
        MicStream(self.make_segmenter()).start()
        self.start_watchdog()
        print("[listening] speak any time; Ctrl-C to end and print the latency/token summary")
        while True:
            job = self.utt_q.get()
            if job[0] == "say":
                self.say(job[1])
                continue
            if job[0] == "hangup":
                self.hang_up(job[1], job[2])
                return
            _, audio, t_eos, meta = job
            self.run_utterance(audio, t_eos, meta)
            if self.last.get("ended"):
                return

    def run_text(self, caller_id: str | None = None, caller_name: str | None = None, phone: str | None = None):
        print("[text mode] type a question; empty line or 'quit' to end")
        self.start_call(caller_id, caller_name, channel="text", phone=phone)
        while True:
            try:
                text = input("> ").strip()
            except EOFError:
                break
            if not text or text.lower() in {"quit", "exit"}:
                break
            t = time.perf_counter()
            self.handle(text, t, t)
            if self.last.get("ended"):
                break
        call = self.calls.current
        if call and call["turns"] and "rating" not in call:
            try:
                r = input("How would you rate this call, 1-5? (Enter to skip) ").strip()
            except EOFError:
                r = ""
            if r.isdigit() and 1 <= int(r) <= 5:
                self.rate(call["call_id"], int(r), via="text")
        self.end_call("caller ended the call")

    def summary(self):
        self.end_call("agent stopped")
        print("\n" + "=" * 60)
        print(self.lat.summary())
        print(self.tokens.summary())
        print(f"Latency log: {self.lat.path}")
        print("=" * 60)


def main():
    ap = argparse.ArgumentParser(description="Harbor & Pine voice agent")
    ap.add_argument("--text", action="store_true", help="type instead of speak")
    ap.add_argument("--mock-llm", action="store_true", help="offline canned LLM (no API key)")
    ap.add_argument("--no-audio", action="store_true", help="print replies instead of speaking")
    ap.add_argument("--ui", action="store_true", help="serve the web UI (hold to talk) on localhost")
    ap.add_argument("--port", type=int, default=8765, help="web UI port")
    ap.add_argument("--no-mic", action="store_true", help="web UI without a microphone (type only)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the web UI in a browser")
    ap.add_argument("--mic", default=None, help="microphone: auto (default), default, or part of its name")
    ap.add_argument("--caller", default=None, help="caller's name (terminal calls; the web UI asks on its start screen)")
    ap.add_argument("--max-call-min", type=float, default=None,
                    help=f"end calls after this many minutes (default {config.CALL_MAX_S // 60})")
    ap.add_argument("--caller-phone", default=None, help="caller's phone number (for callbacks)")
    ap.add_argument("--caller-id", default=None, help="customer ID the call is filed under (default: the name, or guest)")
    args = ap.parse_args()
    if args.mic:
        config.MIC_DEVICE = args.mic
    if args.max_call_min:
        config.CALL_MAX_S = int(args.max_call_min * 60)
    text_mode = args.text or (args.ui and args.no_mic)
    agent = VoiceAgent(text_mode=text_mode, mock_llm=args.mock_llm, no_audio=args.no_audio)
    try:
        if args.ui:
            from .ui import serve
            serve(agent, port=args.port, mic=not args.no_mic, open_browser=not args.no_browser)
        elif args.text:
            agent.run_text(args.caller_id or args.caller, args.caller, args.caller_phone)
        else:
            agent.start_call(args.caller_id or args.caller, args.caller, channel="voice", phone=args.caller_phone)
            agent.run_voice()
    except KeyboardInterrupt:
        pass
    finally:
        agent.summary()


if __name__ == "__main__":
    main()
