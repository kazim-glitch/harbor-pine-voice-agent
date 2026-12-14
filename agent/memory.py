"""Conversation history inside a token budget + a persistent index of every answer given.

History budget = 600 tokens (config.HISTORY_TOKEN_BUDGET). Justification:
- measured on 19 real exchanges: median 54 tokens (question 5 + answer 47), p90 95, max 101;
  a three-part answer is ~150. 600 tokens keeps the last ~6-11 exchanges; follow-ups ("and for
  $8M?", "the Starter one") reach back 1-3. Oldest exchanges drop first.
- retrieved KB text is NOT stored in history (it is re-retrieved each turn), so the
  whole prompt stays ~1.2k tokens and TTFT does not creep up as the call gets longer.
"""
import json
import re
import time
from pathlib import Path

from . import config
from .fees import parse_amounts
from .retrieval import tokenize


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)   # ~4 chars/token for English; cheap and good enough


class History:
    def __init__(self, budget: int = config.HISTORY_TOKEN_BUDGET):
        self.budget = budget
        self.turns: list[tuple[str, str]] = []   # (user, assistant)

    def add(self, user: str, assistant: str) -> None:
        self.turns.append((user, assistant))
        while len(self.turns) > 1 and self.tokens() > self.budget:
            self.turns.pop(0)                    # oldest exchange goes first

    def tokens(self) -> int:
        return sum(est_tokens(u) + est_tokens(a) for u, a in self.turns)

    def messages(self) -> list[dict]:
        msgs = []
        for u, a in self.turns:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        return msgs

    def last_user(self) -> str | None:
        return self.turns[-1][0] if self.turns else None


# "and for $8M?", "what about a trust?", also after a filler: "okay, what about 25?"
FOLLOWUP_START = re.compile(r"^\s*(?:(?:ok(?:ay)?|well|um+|uh+|yeah|yes|right|alright|oh|hmm+)[,.!]?\s+)*"
                            r"(and|what about|how about|what if|same|also|then|ok so|so)\b", re.I)
PRONOUN = re.compile(r"\b(that|it|those|this one|them)\b", re.I)
QUESTION_START = re.compile(r"^\s*(what|what's|whats|how|when|where|who|why|which|can|could|do|does|is|are|"
                            r"should|will|would|tell)\b", re.I)
GENERIC_OFFER = re.compile(r"\b(anything|something)\s+else\b|\belse\s+(i|we)\s+can\b", re.I)


def answers_our_question(text: str, history: "History") -> bool:
    """A short reply ("yes please", "the managed one", "Starter") to a specific question the agent
    just asked ("Which one: a managed account or the Starter Portfolio?"). Not a reply to the generic
    "Anything else I can help with?", and not to a question the caller never heard (interrupted)."""
    if not history.turns:
        return False
    last = history.turns[-1][1].strip()
    if not last.endswith("?"):
        return False
    asked = re.split(r"(?<=[.!])\s+", last)[-1]
    words = re.findall(r"[A-Za-z0-9$']+", text)
    return not GENERIC_OFFER.search(asked) and 0 < len(words) <= 6 and not QUESTION_START.search(text)


def is_followup(text: str, history: History) -> bool:
    """Elliptical utterances after an earlier turn lean on history:
    starts with "and / what about / how about ...", OR is short (<= 6 words) with a pronoun,
    OR has no words at all besides amounts ("$8M?"), OR is a short reply to the agent's own question."""
    if not history.turns:
        return False
    words = re.findall(r"[A-Za-z']+", text)
    if FOLLOWUP_START.search(text):
        return True
    if len(words) <= 6 and PRONOUN.search(text):
        return True
    if answers_our_question(text, history):
        return True
    return not [t for t in tokenize(text) if t.isalpha()]


class AnswerIndex:
    """Append-only JSONL of every answered question. A later standalone question that is
    near-identical (Jaccard >= 0.8 on content words, same dollar amounts, same KB version)
    replays the stored answer and skips the LLM entirely."""

    def __init__(self, path: Path = config.ANSWER_INDEX, kb_hash: str = ""):
        self.path = Path(path)
        self.kb_hash = kb_hash
        self.rows: list[dict] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # answers from an older KB, and follow-up answers, are never replayed
                if r.get("kb_hash") == kb_hash and r.get("standalone"):
                    self.rows.append(r)

    @staticmethod
    def _key(q: str) -> tuple[set, list]:
        return set(tokenize(q)), sorted(parse_amounts(q))

    def lookup(self, question: str) -> dict | None:
        toks, amts = self._key(question)
        if not toks:
            return None
        best, best_sim = None, 0.0
        for r in self.rows:
            rt = set(r["tokens"])
            sim = len(toks & rt) / len(toks | rt)
            if sim > best_sim and r["amounts"] == amts:
                best, best_sim = r, sim
        return best if best_sim >= config.CACHE_SIMILARITY else None

    def add(self, question: str, answer: str, sources: list[str], standalone: bool) -> None:
        toks, amts = self._key(question)
        row = {"ts": time.time(), "question": question, "tokens": sorted(toks), "amounts": amts,
               "answer": answer, "sources": sources, "kb_hash": self.kb_hash,
               "standalone": standalone}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if standalone:                 # follow-up answers depend on context: index, never replay
            self.rows.append(row)
