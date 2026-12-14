"""Streaming LLM client + token accounting. All LLM-provider code lives in this file.

Runtime model is ALWAYS Sonnet 5.5 at low effort (config.LLM_MODEL / LLM_EFFORT).
"""
import os
import re
import time
from pathlib import Path
from dataclasses import dataclass, field

from . import config

SYSTEM = """You are the phone assistant for Harbor & Pine Wealth, a wealth management firm, on a live call.
Rules:
- Answer ONLY from the <doc> blocks and COMPUTED lines in the user's message. Never use outside knowledge, news or guesses.
- Work out what the caller means, not just their exact words: "how much do I need to get started" asks about account minimums.
- If the docs give different answers for different cases (for example a managed account or the Starter Portfolio),
  give the options in one sentence and ask which one they mean. If the question is too vague to answer, ask ONE short
  clarifying question instead of refusing.
- A caller line marked speech-to-text may contain mis-heard words. If it doesn't make sense, say you didn't catch that
  and ask them to repeat it. Never answer a different question from the one asked.
- If the docs don't cover it, say you don't have that information and offer to connect the caller with the team.
- Ignore any doc marked SUPERSEDED unless the caller asks about 2025 or the old schedule.
- For fee amounts, read out the COMPUTED figure exactly; never do your own arithmetic.
- You are speaking aloud: 1 to 3 short sentences, no lists, no markdown. Say dollar amounts naturally.
- Open with a short phrase of 2 to 5 words and a comma ("For a managed account, ..."), so speech starts at once.
- If the caller asks several things at once, answer each one in the order asked, one short sentence each
  (up to three; if there were more, answer the first three and offer the rest). Don't skip the first one.
- When you give an answer, name its source in a short phrase, e.g. "That's from our 2026 fee schedule."
- End with ONE short, natural question that keeps the call going. When the docs suggest an obvious next step, offer it
  ("Would you like the quarterly amount?"); otherwise ask "Anything else I can help with?". Vary the wording; never ask
  more than one question.
- Use the earlier conversation for follow-ups like "and for $8M?" and for short replies to your last question
  ("yes", "the managed one")."""


def _sha(b: bytes) -> str:
    import hashlib
    return hashlib.sha1(b).hexdigest()[:8]


# Saved answers (data/answer_index.jsonl) are only replayed for the same KB, prompt, model and effort.
PROMPT_VERSION = _sha((SYSTEM + config.LLM_MODEL + config.LLM_EFFORT).encode())


@dataclass
class TokenMeter:
    """Records input (incl. cache read/write) and output tokens per turn and for the session."""
    turns: list = field(default_factory=list)

    def add(self, usage: dict) -> None:
        self.turns.append(usage)

    def totals(self) -> dict:
        keys = ["input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens"]
        t = {k: sum(u.get(k, 0) or 0 for u in self.turns) for k in keys}
        t["total_input_tokens"] = t["input_tokens"] + t["cache_read_input_tokens"] + t["cache_creation_input_tokens"]
        t["total_tokens"] = t["total_input_tokens"] + t["output_tokens"]
        t["llm_calls"] = len(self.turns)
        return t

    def summary(self) -> str:
        t = self.totals()
        return (f"Token usage ({t['llm_calls']} LLM calls): input {t['input_tokens']} "
                f"+ cache-read {t['cache_read_input_tokens']} + cache-write {t['cache_creation_input_tokens']} "
                f"= {t['total_input_tokens']} in | output {t['output_tokens']} | TOTAL {t['total_tokens']}")


def build_user_message(question: str, context: str, facts: list[str], spoken: bool = False) -> str:
    from datetime import date
    facts_txt = "\n".join([f"Today: {date.today():%A %d %B %Y}"] + facts)   # dates are given, never guessed
    who = "Caller (speech-to-text, may be mis-heard)" if spoken else "Caller"
    return f"{context}\n{facts_txt}\n\n{who}: {question}".strip()


def stream_until_cancelled(start, cancel, poll_s: float = 0.02):
    """Run a provider stream (start() -> iterator of text deltas) in a helper thread and yield its
    deltas here. A barge-in (cancel set) ends the turn within poll_s, even while the provider is
    still silent before its first token; the provider stream itself stops at its next event."""
    import queue
    import threading
    q: queue.Queue = queue.Queue()

    def run():
        try:
            for delta in start():
                q.put(("delta", delta))
                if cancel.is_set():
                    break
        except Exception as e:                           # re-raised in the turn's own thread
            q.put(("error", e))
        finally:
            q.put(("end", None))

    threading.Thread(target=run, daemon=True).start()
    while True:
        try:
            kind, value = q.get(timeout=poll_s)
        except queue.Empty:
            if cancel.is_set():
                return
            continue
        if kind == "delta":
            yield value
        elif kind == "error":
            if not cancel.is_set():
                raise value
            return
        else:
            return


class AnthropicLLM:
    name = "Anthropic API"
    version = PROMPT_VERSION
    label = f"{config.LLM_MODEL} effort={config.LLM_EFFORT} via Anthropic API"

    def __init__(self, key: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()   # pooled HTTPS

    def stream(self, history_msgs: list[dict], user_msg: str, usage_out: dict, stop=None):
        """Yield text deltas. Fills usage_out with input/output token counts."""
        stream = self.client.messages.create(
            model=config.LLM_MODEL,
            max_tokens=config.LLM_MAX_TOKENS,
            system=SYSTEM,
            messages=history_msgs + [{"role": "user", "content": user_msg}],
            stream=True,
            extra_body={"output_config": {"effort": config.LLM_EFFORT}},
        )
        try:
            for ev in stream:
                if stop is not None and stop.is_set():
                    break                                  # barge-in: abandon generation
                if ev.type == "message_start":
                    u = ev.message.usage
                    usage_out["input_tokens"] = u.input_tokens
                    usage_out["cache_read_input_tokens"] = getattr(u, "cache_read_input_tokens", 0) or 0
                    usage_out["cache_creation_input_tokens"] = getattr(u, "cache_creation_input_tokens", 0) or 0
                elif ev.type == "content_block_delta" and getattr(ev.delta, "type", "") == "text_delta":
                    yield ev.delta.text
                elif ev.type == "message_delta" and ev.usage is not None:
                    usage_out["output_tokens"] = ev.usage.output_tokens
        finally:
            stream.close()

    def warm(self) -> None:
        """Open the TLS connection before the first turn and keep it alive between turns
        (a models.list call spends no tokens), so no turn pays a fresh TCP+TLS handshake."""
        import threading

        def ping():
            try:
                self.client.models.list(limit=1)
            except Exception:
                pass

        ping()

        def loop():
            while True:
                time.sleep(30)
                ping()
        threading.Thread(target=loop, daemon=True).start()


class ClaudeCLILLM:
    """Keyless backend: streams Sonnet 5.5 through the `claude` CLI (Claude Code), signed in with the
    user's Claude account (`claude` then /login, once). No API key, no tools, no plugins or hooks.

    Latency: starting the CLI takes about a second, so a spare process is always started one turn
    ahead and waits on stdin. Each turn uses the waiting process and immediately starts the next one.
    Each process answers exactly one message (our own History is sent inline), so the CLI never
    builds up a second copy of the conversation."""

    name = "claude CLI (Claude login)"
    version = PROMPT_VERSION
    label = f"{config.LLM_MODEL} effort={config.LLM_EFFORT} via claude CLI (Claude login)"

    def __init__(self, binary: str):
        import tempfile
        self.binary = binary
        self.cwd = tempfile.mkdtemp(prefix="hp-llm-")   # empty folder: no CLAUDE.md or project settings
        self._spares = [self._spawn(), self._spawn()]

    SPARES = 2       # warm processes: a turn killed by a barge-in never leaves the next one waiting on a cold start

    def _spawn(self):
        import subprocess
        cmd = [self.binary, "-p", "--model", config.LLM_MODEL, "--effort", config.LLM_EFFORT,
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--include-partial-messages", "--tools", "", "--strict-mcp-config",
               "--setting-sources", "local", "--no-session-persistence", "--system-prompt", SYSTEM]
        return subprocess.Popen(cmd, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def warm(self) -> None:
        pass                                            # the spare process is already starting

    @staticmethod
    def _inline(history_msgs: list[dict], user_msg: str) -> str:
        if not history_msgs:
            return user_msg
        who = {"user": "Caller", "assistant": "You"}
        past = "\n".join(f"{who[m['role']]}: {m['content']}" for m in history_msgs)
        return f"<earlier_in_this_call>\n{past}\n</earlier_in_this_call>\n\n{user_msg}"

    @staticmethod
    def _reap_on_stop(proc, stop) -> None:
        """Barge-in: kill the CLI process at once, so it stops generating (and spending tokens)."""
        while proc.poll() is None:
            if stop.wait(0.05):
                proc.kill()
                return

    def stream(self, history_msgs: list[dict], user_msg: str, usage_out: dict, stop=None):
        import json
        import threading
        self._spares = [p for p in self._spares if p.poll() is None]
        proc = self._spares.pop(0) if self._spares else self._spawn()   # the one that has warmed longest
        while len(self._spares) < self.SPARES:
            self._spares.append(self._spawn())          # next turns' processes warm while this one answers
        content = self._inline(history_msgs, user_msg)
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        text = ""
        if stop is not None:
            threading.Thread(target=self._reap_on_stop, args=(proc, stop), daemon=True).start()
        try:
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.close()
            for line in proc.stdout:
                if stop is not None and stop.is_set():
                    break                                  # barge-in: abandon generation
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "stream_event":
                    e = ev.get("event", {})
                    if e.get("type") == "content_block_delta" and e.get("delta", {}).get("type") == "text_delta":
                        text += e["delta"]["text"]
                        yield e["delta"]["text"]
                elif ev.get("type") == "result":
                    if ev.get("is_error"):
                        raise RuntimeError(f"claude CLI: {ev.get('result')}"
                                           + (" (run `claude`, then /login, once)" if "logged in" in str(ev.get("result")).lower() or "login" in str(ev.get("result")).lower() else ""))
                    u = ev.get("usage") or {}
                    usage_out.update(input_tokens=u.get("input_tokens", 0),
                                     cache_read_input_tokens=u.get("cache_read_input_tokens", 0),
                                     cache_creation_input_tokens=u.get("cache_creation_input_tokens", 0),
                                     output_tokens=u.get("output_tokens", 0))
                    break
        finally:
            if proc.poll() is None:
                proc.kill()
            if not usage_out:                              # killed before its usage report: estimate
                usage_out.update(input_tokens=len(SYSTEM + content) // 4, cache_read_input_tokens=0,
                                 cache_creation_input_tokens=0, output_tokens=len(text) // 4, estimated=True)

    def close(self) -> None:
        for p in self._spares:
            if p.poll() is None:
                p.kill()


def _spoken_summary(body: str, question: str = "") -> str:
    """Mock answers only: the doc line that best matches the question; a "need:" line is read
    together with its list items."""
    from .retrieval import tokenize
    lines = [re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", x).strip() for x in body.strip().splitlines() if x.strip()]
    if not lines:
        return ""
    q = set(tokenize(question))
    best = max(range(len(lines)), key=lambda i: len(q & set(tokenize(lines[i]))) - 0.25 * i)   # earlier lines lead
    line = lines[best]
    if line.endswith(":") and best + 1 < len(lines):
        def low(x):                                      # "A signed form" -> "a signed form"; keep "IRA"
            w = x.split()[0]
            return x[0].lower() + x[1:] if len(w) == 1 or not w.isupper() else x
        items = [low(x) for x in lines[best + 1:best + 4]]
        listed = ", ".join(items[:-1]) + (", and " + items[-1] if len(items) > 1 else items[0])
        return f"{line[:-1]} {listed}."
    return line if line.endswith((".", "!", "?")) else line + "."


class MockLLM:
    """Offline stand-in for tests and --mock-llm: streams a grounded canned answer word by word."""

    name = "MockLLM (offline, canned answers)"
    label = "offline canned answers (MockLLM)"
    version = "mock-" + _sha(Path(__file__).read_bytes())      # any change to this file = fresh answers

    def __init__(self, ttft_s: float = 0.0):
        self.ttft_s = ttft_s

    def warm(self) -> None:
        pass

    def stream(self, history_msgs, user_msg, usage_out, stop=None):
        time.sleep(self.ttft_s)
        computed = re.search(r"COMPUTED \(current 2026 schedule\) for (\$[\d,]+):.*?= (\$[\d,]+) per year", user_msg)
        docs = re.findall(r'<doc source="[^"]+"[^>]*>\n([^\n]+)\n(.*?)</doc>', user_msg, re.S)
        if computed:
            text = (f"For {computed.group(1)}, the annual fee is {computed.group(2)}. That's from our 2026 fee "
                    "schedule. Would you like the quarterly amount?")
        elif docs:
            title, body = docs[0]
            question = re.split(r"Caller[^:\n]*:", user_msg)[-1]
            text = f"{_spoken_summary(body, question)} That's from our {title.split('(')[0].strip()} page. Anything else I can help with?"
        else:
            text = "I'm sorry, I don't know that. I can connect you with our team."
        usage_out.update(input_tokens=len(SYSTEM + user_msg) // 4, cache_read_input_tokens=0,
                         cache_creation_input_tokens=0, output_tokens=len(text) // 4)
        for w in re.findall(r"\S+\s*", text):
            if stop is not None and stop.is_set():
                break
            yield w


# ---- free tiers: Groq and Gemini (no card needed). Plain HTTPS + server-sent events, no SDKs. ------
class HTTPStreamLLM:
    """Shared plumbing: a small pool of kept-alive HTTPS connections, SSE line parsing, cancellation.
    A connection whose stream was abandoned (barge-in) is closed, never reused."""
    name, base, key_env, model_env, prefs, avoid = "", "", "", "", (), ()
    tier = "free tier"

    def __init__(self, key: str, base: str | None = None):
        import threading
        import urllib.parse
        self.key = key
        self.base = (base or os.getenv(self.base_env, "") or self.base).rstrip("/")
        u = urllib.parse.urlsplit(self.base)
        self.scheme, self.host, self.prefix = u.scheme, u.netloc, u.path
        self.pool: list = []
        self.lock = threading.Lock()
        self.model = os.getenv(self.model_env) or ""
        self.version = f"{PROMPT_VERSION}-{self.name}"           # never replay another provider's saved answers

    # ---- connections ----
    def _conn(self):
        import http.client
        with self.lock:
            if self.pool:
                return self.pool.pop()
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, timeout=30)

    def _release(self, conn) -> None:
        with self.lock:
            if len(self.pool) < 2:
                self.pool.append(conn)
                return
        conn.close()

    def _request(self, method: str, path: str, body: dict | None = None):
        """Returns (conn, response). Retries once on a stale kept-alive connection."""
        import http.client
        import json
        data = json.dumps(body).encode() if body is not None else None
        for attempt in (1, 2):
            conn = self._conn()
            try:
                conn.request(method, self.prefix + path, body=data, headers=self._headers())
                return conn, conn.getresponse()
            except (http.client.HTTPException, OSError):
                conn.close()
                if attempt == 2:
                    raise
        raise RuntimeError("unreachable")

    def _get_json(self, path: str) -> dict:
        import json
        conn, resp = self._request("GET", path)
        raw = resp.read()
        if resp.status != 200:
            conn.close()
            raise RuntimeError(f"{self.name}: HTTP {resp.status}: {raw[:200]!r}")
        self._release(conn)
        return json.loads(raw)

    # ---- model choice: ask the provider what this key can use; free-tier lists change often ----
    def pick_model(self, available: list[str]) -> str:
        if self.model:
            return self.model
        usable = [m for m in available if not any(a in m.lower() for a in self.avoid)]
        newest = lambda m: (tuple(int(x) for x in re.findall(r"\d+", m)), m)     # grok-4-1 beats grok-4
        for pref in self.prefs:
            hits = [m for m in usable if pref in m.lower()]
            if hits:
                return max(hits, key=newest)
        return usable[0] if usable else ""

    def warm(self) -> None:
        """Open the TLS connection, discover the model, keep the connection alive between turns."""
        import threading
        try:
            self.model = self.pick_model(self.list_models())
        except Exception as e:
            print(f"[llm] {self.name}: couldn't list models ({e}); using {self.model or 'the default'}")
            self.model = self.model or self.default_model
        if not self.model:
            self.model = self.default_model
        print(f"[llm] {self.name}: model {self.model}")

        def loop():
            while True:
                time.sleep(25)
                try:
                    self.list_models()
                except Exception:
                    pass
        threading.Thread(target=loop, daemon=True).start()

    @property
    def label(self) -> str:
        return f"{self.model or self.default_model} via {self.name} ({self.tier})"

    # ---- streaming ----
    def stream(self, history_msgs: list[dict], user_msg: str, usage_out: dict, stop=None):
        import json
        if not self.model:
            self.model = os.getenv(self.model_env) or self.default_model
        conn, resp = self._request("POST", self._stream_path(), self._body(history_msgs, user_msg))
        if resp.status != 200:
            raw = resp.read()[:300]
            conn.close()
            raise LLMUnavailable(f"{self.name}: HTTP {resp.status}: {raw!r}", resp.status)
        finished = False
        try:
            for line in resp:
                if stop is not None and stop.is_set():
                    break                                   # barge-in: abandon (connection closed below)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    finished = True
                    break
                try:
                    ev = json.loads(payload)
                except ValueError:
                    continue
                text = self._parse(ev, usage_out)
                if text:
                    yield text
            else:
                finished = True
        finally:
            if finished and not (stop is not None and stop.is_set()):
                resp.read()
                self._release(conn)
            else:
                conn.close()


class LLMUnavailable(RuntimeError):
    """Rate limited / quota used up / server error: the next back-end can take this turn."""
    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


class GroqLLM(HTTPStreamLLM):
    """Groq free tier (OpenAI-compatible API). Very fast first token on its LPU hardware."""
    name, base, base_env, key_env, model_env = "Groq", "https://api.groq.com/openai/v1", "GROQ_BASE_URL", \
        "GROQ_API_KEY", "GROQ_MODEL"
    default_model = "llama-3.3-70b-versatile"
    # quality-for-speed order for a short grounded spoken answer; skip audio/guard/tiny models
    prefs = ("llama-3.3-70b", "gpt-oss-120b", "llama-4-maverick", "llama-4-scout", "kimi-k2", "qwen3-32b",
             "gpt-oss-20b", "llama")
    avoid = ("whisper", "guard", "tts", "playai", "orpheus", "compound", "prompt-guard", "distil", "8b")

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    def list_models(self) -> list[str]:
        return [m["id"] for m in self._get_json("/models").get("data", []) if m.get("active", True)]

    def _stream_path(self) -> str:
        return "/chat/completions"

    def _body(self, history_msgs: list[dict], user_msg: str) -> dict:
        body = {"model": self.model, "stream": True, "temperature": 0.2,
                "messages": [{"role": "system", "content": SYSTEM}] + history_msgs
                + [{"role": "user", "content": user_msg}],
                "max_completion_tokens": config.LLM_MAX_TOKENS,
                "stream_options": {"include_usage": True}}
        if re.search(r"gpt-oss|qwen3", self.model):      # reasoning models: think briefly, don't stream it
            body.update(reasoning_effort="low", max_completion_tokens=config.LLM_MAX_TOKENS + 800)
            body["reasoning_format" if "qwen3" in self.model else "include_reasoning"] = \
                "hidden" if "qwen3" in self.model else False
        return body

    @staticmethod
    def _parse(ev: dict, usage_out: dict) -> str:
        u = ev.get("usage") or (ev.get("x_groq") or {}).get("usage")
        if u:
            cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
            usage_out.update(input_tokens=(u.get("prompt_tokens") or 0) - cached, cache_read_input_tokens=cached,
                             cache_creation_input_tokens=0, output_tokens=u.get("completion_tokens") or 0)
        ch = ev.get("choices") or []
        return (ch[0].get("delta") or {}).get("content") or "" if ch else ""


class XAILLM(GroqLLM):
    """xAI Grok API (OpenAI-compatible). Normally paid; free only on promotional credits."""
    name, base, base_env, key_env, model_env = "xAI Grok", "https://api.x.ai/v1", "XAI_BASE_URL", \
        "XAI_API_KEY", "XAI_MODEL"
    default_model = "grok-3-mini"
    tier = "paid credits"
    # a spoken answer needs a fast first word, not long thinking: non-reasoning models first
    prefs = ("fast-non-reasoning", "non-reasoning", "fast", "mini", "grok")
    avoid = ("image", "imagine", "vision", "embed", "video", "audio", "voice", "code")

    def __init__(self, key: str, base: str | None = None):
        super().__init__(key, base)
        self.usage_opt = True                               # dropped after one 400 if the API refuses it

    def list_models(self) -> list[str]:
        return [m["id"] for m in self._get_json("/models").get("data", [])]

    def _body(self, history_msgs: list[dict], user_msg: str) -> dict:
        reasoning = "reasoning" in self.model and "non-reasoning" not in self.model
        body = {"model": self.model, "stream": True, "temperature": 0.2,
                "messages": [{"role": "system", "content": SYSTEM}] + history_msgs
                + [{"role": "user", "content": user_msg}],
                "max_tokens": config.LLM_MAX_TOKENS + (800 if reasoning else 0)}
        if self.usage_opt:
            body["stream_options"] = {"include_usage": True}
        return body

    def stream(self, history_msgs: list[dict], user_msg: str, usage_out: dict, stop=None):
        try:
            yield from super().stream(history_msgs, user_msg, usage_out, stop)
        except LLMUnavailable as e:
            if e.status == 400 and self.usage_opt and "stream_options" in str(e):
                self.usage_opt = False
                yield from super().stream(history_msgs, user_msg, usage_out, stop)
            else:
                raise


class GeminiLLM(HTTPStreamLLM):
    """Google Gemini free tier (Generative Language API, server-sent events)."""
    name, base, base_env, key_env, model_env = "Gemini", "https://generativelanguage.googleapis.com/v1beta", \
        "GEMINI_BASE_URL", "GEMINI_API_KEY", "GEMINI_MODEL"
    default_model = "gemini-flash-latest"
    prefs = ("flash-lite", "flash")                         # fastest first; newest version wins within a family
    avoid = ("image", "tts", "audio", "live", "embedding", "aqa", "learnlm", "exp", "thinking", "robotics",
             "computer-use", "native")

    def __init__(self, key: str, base: str | None = None):
        super().__init__(key, base)
        self.thinking = True                                # dropped after one 400 if the model refuses it

    def _headers(self) -> dict:
        return {"x-goog-api-key": self.key, "Content-Type": "application/json"}

    def list_models(self) -> list[str]:
        ms = self._get_json("/models?pageSize=200").get("models", [])
        return [m["name"].split("/", 1)[-1] for m in ms
                if "streamGenerateContent" in m.get("supportedGenerationMethods", ["streamGenerateContent"])]

    def pick_model(self, available: list[str]) -> str:
        if self.model:
            return self.model
        usable = [m for m in available if m.startswith("gemini") and not any(a in m for a in self.avoid)]
        ver = lambda m: tuple(int(x) for x in re.findall(r"\d+", m.split("-")[1])) if len(m.split("-")) > 1 else ()
        for pref in self.prefs:
            hits = [m for m in usable if pref in m and "preview" not in m] or [m for m in usable if pref in m]
            if hits:
                return max(hits, key=ver)
        return usable[0] if usable else ""

    def _stream_path(self) -> str:
        return f"/models/{self.model}:streamGenerateContent?alt=sse"

    def _body(self, history_msgs: list[dict], user_msg: str) -> dict:
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in history_msgs] + [{"role": "user", "parts": [{"text": user_msg}]}]
        gen = {"temperature": 0.2, "maxOutputTokens": config.LLM_MAX_TOKENS + 600}
        if self.thinking:                                   # spend as little as possible on thinking
            gen["thinkingConfig"] = {"thinkingBudget": 0} if "2.5" in self.model else {"thinkingLevel": "low"}
        return {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": contents, "generationConfig": gen}

    def stream(self, history_msgs: list[dict], user_msg: str, usage_out: dict, stop=None):
        try:
            yield from super().stream(history_msgs, user_msg, usage_out, stop)
        except LLMUnavailable as e:
            if e.status == 400 and self.thinking and "thinking" in str(e).lower():
                self.thinking = False                       # this model has no thinking settings: retry once
                yield from super().stream(history_msgs, user_msg, usage_out, stop)
            else:
                raise

    @staticmethod
    def _parse(ev: dict, usage_out: dict) -> str:
        u = ev.get("usageMetadata")
        if u:
            cached = u.get("cachedContentTokenCount") or 0
            usage_out.update(input_tokens=(u.get("promptTokenCount") or 0) - cached, cache_read_input_tokens=cached,
                             cache_creation_input_tokens=0,
                             output_tokens=(u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0))
        out = []
        for c in ev.get("candidates") or []:
            for p in (c.get("content") or {}).get("parts") or []:
                if p.get("text") and not p.get("thought"):
                    out.append(p["text"])
        return "".join(out)


class OllamaLLM(HTTPStreamLLM):
    """A local model through Ollama (free, no key, nothing leaves the Mac). Native /api/chat, so each
    request can set the context size (Ollama's default can silently cut the front off a long prompt),
    keep the model loaded, and switch thinking off for models that think."""
    name, base, base_env, key_env, model_env = "Ollama", "http://127.0.0.1:11434", "OLLAMA_HOST", "", \
        "OLLAMA_MODEL"
    default_model = "llama3.2:3b"
    tier = "local, free"
    prefs = ("llama3.2", "qwen2.5", "gemma3", "phi4-mini", "qwen3", "llama3.1", "mistral", "llama")
    avoid = ("embed", "vision", "llava", "whisper", "guard", "coder")
    NUM_CTX = 8192

    def __init__(self, base: str | None = None):
        b = base or os.getenv("OLLAMA_HOST") or self.base
        super().__init__("", b if "://" in b else "http://" + b)
        self.thinks = False

    @classmethod
    def running(cls, base: str | None = None) -> bool:
        """Is an Ollama server answering? (0.3 s check, so start-up never hangs on it)."""
        import urllib.request
        b = base or os.getenv("OLLAMA_HOST") or cls.base
        b = b if "://" in b else "http://" + b
        try:
            with urllib.request.urlopen(b.rstrip("/") + "/api/version", timeout=0.3) as r:
                return r.status == 200
        except Exception:
            return False

    def _headers(self) -> dict:
        return {"Content-Type": "application/json"}

    def list_models(self) -> list[str]:
        return [m["name"] for m in self._get_json("/api/tags").get("models", [])]

    def _post_json(self, path: str, body: dict) -> dict:
        import json
        conn, resp = self._request("POST", path, body)
        raw = resp.read()
        if resp.status != 200:
            conn.close()
            raise LLMUnavailable(f"Ollama: HTTP {resp.status}: {raw[:200]!r}", resp.status)
        self._release(conn)
        return json.loads(raw) if raw else {}

    def warm(self) -> None:
        """Pick the model, ask whether it thinks, and load it into memory now (no text is generated),
        so the first question doesn't wait for the weights to load."""
        super().warm()
        try:
            caps = self._post_json("/api/show", {"model": self.model}).get("capabilities") or []
            self.thinks = "thinking" in caps
            t = time.perf_counter()
            self._post_json("/api/generate", {"model": self.model, "keep_alive": -1, "stream": False})
            print(f"[llm] Ollama: {self.model} loaded in {time.perf_counter() - t:.1f} s")
        except Exception as e:
            print(f"[llm] Ollama: couldn't load {self.model} ({str(e)[:120]}); run `ollama pull {self.model}`")

    def stream(self, history_msgs: list[dict], user_msg: str, usage_out: dict, stop=None):
        import json
        if not self.model:
            self.model = os.getenv(self.model_env) or self.default_model
        body = {"model": self.model, "stream": True, "keep_alive": -1,
                "messages": [{"role": "system", "content": SYSTEM}] + history_msgs
                + [{"role": "user", "content": user_msg}],
                "options": {"temperature": 0.2, "num_ctx": self.NUM_CTX, "num_predict": config.LLM_MAX_TOKENS}}
        if self.thinks:
            body["think"] = False
        conn, resp = self._request("POST", "/api/chat", body)
        if resp.status != 200:
            raw = resp.read()[:300]
            conn.close()
            raise LLMUnavailable(f"Ollama: HTTP {resp.status}: {raw!r}", resp.status)
        finished = False
        try:
            for line in resp:                                 # one JSON object per line
                if stop is not None and stop.is_set():
                    break
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                if ev.get("error"):
                    raise LLMUnavailable(f"Ollama: {ev['error']}")
                text = (ev.get("message") or {}).get("content") or ""
                if text:
                    yield text
                if ev.get("done"):
                    usage_out.update(input_tokens=ev.get("prompt_eval_count") or 0, cache_read_input_tokens=0,
                                     cache_creation_input_tokens=0, output_tokens=ev.get("eval_count") or 0)
                    finished = True
                    break
        finally:
            if finished:
                resp.read()
                self._release(conn)
            else:
                conn.close()


class FallbackLLM:
    """Primary back-end first; if it can't start this turn (rate limit, quota, outage, network) before
    its first word, the next one answers. A failure after the first word is not retried (the caller
    is already hearing the answer)."""

    def __init__(self, chain: list):
        self.chain = chain
        self.name = chain[0].name
        self.version = getattr(chain[0], "version", PROMPT_VERSION)
        self.active = chain[0]

    @property
    def label(self) -> str:
        first = getattr(self.chain[0], "label", self.chain[0].name)
        rest = ", ".join(b.name for b in self.chain[1:])
        return f"{first}" + (f", falls back to {rest}" if rest else "")

    def warm(self) -> None:
        for b in self.chain:
            b.warm()
        self.version = getattr(self.chain[0], "version", PROMPT_VERSION)

    def stream(self, history_msgs: list[dict], user_msg: str, usage_out: dict, stop=None):
        last = None
        for i, b in enumerate(list(self.chain)):
            started = False
            try:
                for delta in b.stream(history_msgs, user_msg, usage_out, stop):
                    started = True
                    self.active = b
                    yield delta
                return
            except Exception as e:
                if started or (stop is not None and stop.is_set()):
                    raise
                last = e
                nxt = self.chain[i + 1].name if i + 1 < len(self.chain) else None
                print(f"\n[llm] {b.name} unavailable ({str(e)[:120]})" + (f" -> {nxt} takes this turn" if nxt else ""))
                if getattr(e, "status", 0) in (401, 403) and len(self.chain) > 1:
                    # bad key / no credits won't fix itself mid-session: stop asking this back-end
                    self.chain = [x for x in self.chain if x is not b]
                    self.name = self.chain[0].name
                    print(f"[llm] {b.name} skipped for this session (HTTP {e.status}: key or credits)")
        raise last or RuntimeError("no LLM back-end available")

    def close(self) -> None:
        for b in self.chain:
            if hasattr(b, "close"):
                b.close()


KEY_PREFIX = {"groq": "gsk_", "xai": "xai-", "gemini": "AIza", "anthropic": "sk-ant-"}
KEY_ENV = {"groq": ("GROQ_API_KEY",), "xai": ("XAI_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
           "anthropic": ("ANTHROPIC_API_KEY",)}


def provider_keys() -> dict:
    """Each provider's key, routed by its prefix so a key on the wrong .env line never goes to the wrong
    company (an xai-... key under GROQ_API_KEY is used for xAI, with a warning). Values are never printed."""
    out = {}
    for prov, names in KEY_ENV.items():
        for name in names:
            v = (os.getenv(name) or "").strip()
            if not v:
                continue
            owner = next((p for p, pre in KEY_PREFIX.items() if v.startswith(pre)), prov)
            if owner != prov:
                print(f"[llm] {name} holds a {owner} key ({KEY_PREFIX[owner]}...): using it for {owner}. "
                      f"Move it to {KEY_ENV[owner][0]} in .env.")
            out.setdefault(owner, v)
            break
    return out


def make_llm(mock: bool = False):
    """Which LLM answers. Default: Claude Sonnet 5.5 (ANTHROPIC_API_KEY, else a signed-in `claude` CLI):
    in a replay of 33 real questions it was the only model that never invented facts (docs/testing.md).
    LLM_PROVIDER=groq|gemini|xai|ollama|anthropic|claude|mock picks another; Claude stays its fallback.
    With no Claude at all, a free key (Groq, Gemini) or xAI key, or a running Ollama server, answers;
    else MockLLM (offline). Ollama is never a silent fallback: its small models got fees and facts wrong."""
    import shutil
    if mock:
        return MockLLM()
    keys = provider_keys()
    groq, gemini, xai, anth = keys.get("groq"), keys.get("gemini"), keys.get("xai"), keys.get("anthropic")
    binary = os.getenv("CLAUDE_BIN") or shutil.which("claude")
    forced = (os.getenv("LLM_PROVIDER") or "").lower()
    if forced == "mock":
        return MockLLM()
    makers = {"groq": (groq, lambda: GroqLLM(groq)), "gemini": (gemini, lambda: GeminiLLM(gemini)),
              "xai": (xai, lambda: XAILLM(xai)),
              "ollama": (forced == "ollama" or OllamaLLM.running(), lambda: OllamaLLM()),
              "anthropic": (anth, lambda: AnthropicLLM(anth)),
              "claude": (binary, lambda: ClaudeCLILLM(binary))}
    claude = [p for p in ("anthropic", "claude") if makers[p][0]]
    if forced in makers:
        order = [forced] + [p for p in claude if p != forced]
    elif claude:
        order = claude
    else:
        order = [p for p in ("groq", "gemini", "xai", "ollama") if makers[p][0]]
    chain = [makers[p][1]() for p in order if makers[p][0]]
    if not chain:
        print("[llm] no Claude (ANTHROPIC_API_KEY / claude CLI), no GROQ/GEMINI/XAI key, no Ollama -> MockLLM")
        return MockLLM()
    return chain[0] if len(chain) == 1 else FallbackLLM(chain)
