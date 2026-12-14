"""Number check: "never make things up" made measurable. Every figure the agent says ($ amounts,
percentages, days, times) must appear in what it was given this turn: the kb/ pages, the COMPUTED fee
lines, the conversation so far, or the caller's own words. Plain Python, no LLM. Each turn's
unsupported numbers are logged (terminal, call records, dashboard) and tested in scripts/eval_call.py."""
import re

NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                            "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
NUMBER_WORDS.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100})
MULT = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "": 1}
# words that are numbers in English but not facts ("one short question", "a one-time form")
NOT_FACTS = {0.0, 1.0}


UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                     "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def _word_numbers(text: str) -> set[float]:
    """Amounts said in words: "two hundred fifty thousand" -> 250000, "fifty-two thousand" -> 52000,
    "two and a half million" -> 2500000, "three business days" -> 3."""
    words = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    out, total, cur, live = set(), 0.0, 0.0, False
    i = 0
    while i <= len(words):
        w = words[i] if i < len(words) else ""
        if w in UNITS or w in TENS:
            cur, live = cur + UNITS.get(w, TENS.get(w, 0)), True
        elif w == "hundred" and live:
            cur = (cur or 1) * 100
        elif w in SCALES and live:
            total, cur = total + (cur or 1) * SCALES[w], 0.0
        elif live and w == "and" and words[i + 1:i + 3] == ["a", "half"]:
            cur, i = cur + 0.5, i + 2                     # "two and a half million"
        elif live and w == "and" and i + 1 < len(words) and (words[i + 1] in UNITS or words[i + 1] in TENS):
            pass                                           # "two hundred and fifty"
        else:
            if live:
                out.add(round(total + cur, 4))
            total, cur, live = 0.0, 0.0, False
        i += 1
    return out


def values(text: str) -> set[float]:
    """Every number in a text, as values: '$2 million' -> 2e6, '$16,000' -> 16000,
    'fifty-two thousand' -> 52000, '0.60%' -> 0.6."""
    out = set()
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(million|thousand|billion|[mk]\b)?", text, re.I):
        v = float(m.group(1).replace(",", ""))
        out.add(round(v * MULT[m.group(2).lower()] if m.group(2) else v, 4))
    return out | _word_numbers(text)


def unsupported(answer: str, given: str) -> list[float]:
    """Numbers in the answer that appear nowhere in what the agent was given."""
    return sorted(values(answer) - values(given) - NOT_FACTS)


def parse_rating(text: str) -> int | None:
    """'Five.' / 'I'd say 4' / 'four out of five' -> the first number 1-5 said, else None."""
    for w in re.findall(r"[a-z]+|\d+", text.lower()):
        v = int(w) if w.isdigit() else NUMBER_WORDS.get(w)
        if v is not None and 1 <= v <= 5:
            return v
    return None
