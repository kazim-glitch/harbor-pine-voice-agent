"""Chunk kb/*.md and rank chunks with a hand-written BM25 (no vector index, no library).

Why BM25: the KB is 20 tiny files (~4 KB). Lexical scoring is sub-millisecond, deterministic,
needs no embedding model download, and handles exact terms like "RMD", "W-9", "wire".
"""
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import config

STOP = set("""a an the is are was were be been of to in on for at by and or with what whats
how do does did i my me we our you your it its this that can could would should will about
from as if any there their they them have has had tell please much many which who when where
why up so than then just also get""".split())


def stem(t: str) -> str:
    """Tiny suffix stripper: advisors->advisor, fees->fee, locked->lock, closures->closure."""
    if len(t) <= 3 or not t.isalpha():
        return t
    if t.endswith("ies"):
        return t[:-3] + "y"
    if t.endswith(("xes", "ches", "shes", "sses", "zzes")):
        return t[:-2]                                    # taxes -> tax, wishes -> wish (not "taxe")
    if t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    if t.endswith("ed") and len(t) > 4:
        return t[:-2]
    if t.endswith("ing") and len(t) > 6:
        return t[:-3]
    return t


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("'", "").replace("\u2019", "")   # "what's" -> "whats" (a stopword)
    toks = re.findall(r"[a-z0-9$%]+(?:[-.][a-z0-9]+)*", text)
    return [stem(t) for t in toks if t not in STOP]


# spoken phrasing -> words the KB actually uses (expands the query only)
_SYN = {"cost": "fee", "charge": "fee", "price": "fee", "expensive": "fee",
        "rmd": "required minimum distribution", "password": "login portal",
        "holiday": "closure closed", "christmas": "closure december", "open": "hours closure",
        "phone": "line service 512", "number": "line service 512", "call": "line service 512",
        "interest": "apy sweep", "cash": "sweep", "fdic": "sweep insurance",
        "office": "about", "redeem": "redemption liquidity", "complain": "complaint",
        "locked": "lock attempt", "document": "onboarding",
        "small": "starter 25,000", "smaller": "starter 25,000", "review": "quarterly semiannual",
        "start": "starter minimum", "begin": "starter minimum", "deposit": "minimum",
        "insured": "fdic insurance sweep", "insure": "fdic insurance sweep", "protected": "fdic insurance",
        "safe": "fdic insurance"}
SYNONYMS = {stem(k): tokenize(v) for k, v in _SYN.items()}


@dataclass
class Chunk:
    source: str          # file name, e.g. "03-fees-2026.md"
    title: str
    text: str
    superseded: bool
    tokens: list


def load_chunks(kb_dir: Path = config.KB_DIR) -> list[Chunk]:
    """One chunk per file, split further only if a file grows past ~600 chars.
    Each chunk is prefixed with the file title so a fragment keeps its meaning."""
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        superseded = "SUPERSEDED" in title.upper()
        body = "\n".join(lines[1:]).strip()
        parts, cur = [], ""
        for para in re.split(r"\n\s*\n", body):
            if cur and len(cur) + len(para) > 600:
                parts.append(cur)
                cur = ""
            cur = (cur + "\n" + para).strip()
        parts.append(cur)
        for p in parts:
            text = f"{title}\n{p}"
            name_words = path.stem.replace("-", " ")
            chunks.append(Chunk(path.name, title, text, superseded,
                                tokenize(text + " " + name_words)))
    return chunks


def kb_hash(kb_dir: Path = config.KB_DIR) -> str:
    h = hashlib.sha1()
    for p in sorted(kb_dir.glob("*.md")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


class Retriever:
    def __init__(self, kb_dir: Path = config.KB_DIR, k1: float = 1.5, b: float = 0.75):
        self.chunks = load_chunks(kb_dir)
        self.k1, self.b = k1, b
        self.tf = [Counter(c.tokens) for c in self.chunks]
        self.avgdl = sum(len(c.tokens) for c in self.chunks) / max(len(self.chunks), 1)
        df = Counter(t for c in self.chunks for t in set(c.tokens))
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.kb_hash = kb_hash(kb_dir)

    def search(self, query: str, k: int = config.TOP_K) -> list[tuple[float, Chunk]]:
        q = tokenize(query)
        q += [s for t in q for s in SYNONYMS.get(t, [])]
        allow_old = bool(re.search(r"\b(2025|last year|previous|old|prior|superseded)\b", query, re.I))
        scored = []
        for c, tf in zip(self.chunks, self.tf):
            dl = len(c.tokens)
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if c.superseded and not allow_old:
                s *= config.SUPERSEDED_PENALTY   # 2025 schedule can never beat 2026
            if s > 0:
                scored.append((s, c))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]

    def search_parts(self, query: str, k: int = config.TOP_K,
                     max_pages: int = config.MAX_CONTEXT_PAGES) -> list[tuple[float, "Chunk"]]:
        """Top-k for the whole question, plus the best page for each part of a multi-part question,
        so "minimum? ... fee on $2M? ... withdrawals?" keeps the first part's page even when the
        later parts outscore it. A one-part question gets exactly search()."""
        hits = self.search(query, k)
        parts = split_parts(query)
        if len(parts) < 2:
            return hits
        seen = {id(c) for _, c in hits}
        for p in parts:
            best = self.search(p, 1)
            if best and id(best[0][1]) not in seen and len(hits) < max_pages:
                hits.append(best[0])
                seen.add(id(best[0][1]))
        return hits


# "...account? And what would the fee be..." / "...trust account and whether you charge for referrals"
PART_SPLIT = re.compile(r"(?<=[.?!])\s+|[,;]?\s+\b(?:and|also|plus|or)\s+(?=(?:also\s+)?(?:what|what's|whats|"
                        r"how|when|where|who|why|which|whether|if|can|could|do|does|is|are|should|will|would)\b)", re.I)


def split_parts(text: str) -> list[str]:
    """A multi-part question -> its parts. Fragments with fewer than 2 content words join the previous."""
    parts: list[str] = []
    for p in (x.strip() for x in PART_SPLIT.split(text) if x and x.strip()):
        if parts and len([t for t in tokenize(p) if t.isalpha()]) < 2:
            parts[-1] += " " + p
        else:
            parts.append(p)
    return parts


def format_context(hits: list[tuple[float, Chunk]]) -> str:
    blocks = []
    for _, c in hits:
        tag = " [SUPERSEDED - do not use unless asked about 2025]" if c.superseded else ""
        blocks.append(f"<doc source=\"{c.source}\"{tag}>\n{c.text}\n</doc>")
    return "\n".join(blocks)
