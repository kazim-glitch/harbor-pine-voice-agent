"""One record per call, per caller: every turn (question, answer, pages, latency, tokens, number check)
plus the caller's rating at the end. Append-only JSONL (data/calls.jsonl), read by the web dashboard.

  {"type": "call", "call_id", "caller": {"id", "name"}, "channel", "started", "ended", "end_reason",
   "turns": [...], "summary": {...}}
  {"type": "feedback", "call_id", "rating" (1-5), "comment", "via": "voice" | "page", "ts"}

Callers are identified by whatever the call starts with: a customer id / name typed on the start
screen, `--caller` in the terminal, or (on a phone line) the caller's number. No audio is stored."""
import json
import statistics
import threading
import time
import uuid
from pathlib import Path

from . import config


def summarize(turns: list[dict]) -> dict:
    llm = [t for t in turns if t.get("usage")]
    v2v = [t["latency"]["v2v"] for t in turns if (t.get("latency") or {}).get("v2v") is not None]
    v2v_llm = [t["latency"]["v2v"] for t in llm if (t.get("latency") or {}).get("v2v") is not None]
    tok = {k: sum((t.get("usage") or {}).get(k, 0) or 0 for t in turns)
           for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")}
    tok["total"] = sum(tok.values())
    return {"turns": len(turns), "llm_turns": len(llm),
            "answered": sum(1 for t in turns if not t.get("blocked")),
            "refused": sum(1 for t in turns if t.get("blocked") in ("out_of_scope", "not_in_kb", "too_long", "no_content")),
            "unclear": sum(1 for t in turns if t.get("blocked") == "unclear"),
            "interrupted": sum(1 for t in turns if t.get("interrupted")),
            "followups": sum(1 for t in turns if t.get("followup")),
            "saved_answers": sum(1 for t in turns if t.get("cache_hit")),
            "unsupported_numbers": sum(1 for t in turns if t.get("unsupported")),
            "callbacks": sum(1 for t in turns if t.get("callback_id")),
            "p50_v2v": round(statistics.median(v2v), 1) if v2v else None,
            "p50_v2v_llm": round(statistics.median(v2v_llm), 1) if v2v_llm else None,
            "max_v2v": round(max(v2v), 1) if v2v else None,
            "tokens": tok}


class CallLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.current: dict | None = None
        self.lock = threading.Lock()

    def start(self, caller_id: str | None = None, caller_name: str | None = None, channel: str = "web",
              phone: str | None = None) -> dict:
        self.end("new call")
        cid = (caller_id or "").strip() or "guest"
        self.current = {"type": "call", "call_id": time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4],
                        "caller": {"id": cid, "name": (caller_name or "").strip() or cid,
                                   "phone": (phone or "").strip() or None},
                        "channel": channel, "started": time.time(), "turns": []}
        return self.current

    def add_turn(self, row: dict) -> None:
        if self.current is not None:
            self.current["turns"].append(row)

    def end(self, reason: str = "ended", keep_empty: bool = False) -> dict | None:
        """Write the finished call. Calls with no turns are dropped, unless we hung up on them (silence)."""
        with self.lock:
            call, self.current = self.current, None
        if call is None or not (call["turns"] or keep_empty):
            return None
        call.update(ended=time.time(), end_reason=reason, summary=summarize(call["turns"]))
        self._append(call)
        return call

    def feedback(self, call_id: str, rating: int | None, comment: str = "", via: str = "page") -> None:
        if self.current is not None and self.current["call_id"] == call_id:
            self.current["rating"] = rating                   # said by voice before the call was saved
        self._append({"type": "feedback", "call_id": call_id, "rating": rating, "comment": comment[:500],
                      "via": via, "ts": time.time()})

    # ---- callbacks the team has to make ----------------------------------------------------
    def add_callback(self, fields: dict) -> dict:
        cb = {"type": "callback", "callback_id": "cb-" + uuid.uuid4().hex[:8], "status": "open",
              "requested": time.time(), **fields}
        self._append(cb)
        return cb

    def update_callback(self, callback_id: str, status: str, note: str = "") -> None:
        self._append({"type": "callback_update", "callback_id": callback_id, "status": status,
                      "note": note[:300], "ts": time.time()})

    def load_callbacks(self) -> list[dict]:
        """Every callback with its latest status: open ones first, oldest first (call those first)."""
        cbs = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("type") == "callback":
                    cbs[r["callback_id"]] = r
                elif r.get("type") == "callback_update" and r.get("callback_id") in cbs:
                    cbs[r["callback_id"]].update(status=r["status"], updated=r["ts"],
                                                 note=r.get("note") or cbs[r["callback_id"]].get("note"))
        return sorted(cbs.values(), key=lambda c: (c["status"] != "open", c["requested"] if c["status"] == "open"
                                                   else -c.get("updated", c["requested"])))

    def _append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def load(self) -> list[dict]:
        """Every finished call, newest first, with its latest feedback attached."""
        calls, fb = {}, {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("type") == "call":
                    calls[r["call_id"]] = r
                elif r.get("type") == "feedback":
                    prev = fb.get(r["call_id"], {})
                    fb[r["call_id"]] = {**prev, **{k: v for k, v in r.items() if v not in (None, "")}}
        for cid, f in fb.items():
            if cid in calls:
                calls[cid]["feedback"] = f
        return sorted(calls.values(), key=lambda c: -c["started"])


def default_path(mock: bool) -> Path:
    return config.DATA_DIR / ("calls.mock.jsonl" if mock else "calls.jsonl")
