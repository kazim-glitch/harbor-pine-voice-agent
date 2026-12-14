"""Callbacks: the caller asks for a person, or says yes to the agent's offer to connect them with the
team. The agent then takes a phone number (unless it already has one), files a callback for the team
(data/calls.jsonl, shown on /dashboard under "Callbacks to make") and confirms with a fixed line.
Plain Python, no LLM, 0 tokens."""
import re

# "can someone call me back", "I'd like to speak to an advisor", "connect me with the team"
REQUEST = re.compile(r"""
    \b(call|ring|phone)\s+me(\s+back)?\b
  | \bcall\s*back\b | \bcallback\b
  | \b(speak|talk)\s+(to|with)\s+(a|an|some|someone|somebody|the|your|my|a\s+real)?\s*
        (person|human|someone|somebody|advisor|adviser|agent|representative|rep|team|manager|people)\b
  | \b(connect|transfer|put)\s+me\s+(through\s+)?(to|with)\b
  | \b(have|get)\s+(someone|somebody|an?\s+advisor|the\s+team|your\s+team)\s+(to\s+)?(call|contact|reach)\b
  | \b(contact|reach|call|get)\s+(the|your|an?|my)\s+(team|advisor|adviser|person|human|representative)\b
""", re.I | re.X)
# the agent's own offer, in its last answer: "Would you like me to connect you with the team?"
OFFER = re.compile(r"connect\s+you\s+with|have\s+(someone|the\s+team|our\s+team|an\s+advisor)\s+(call|reach|contact)"
                   r"|call\s+you\s+back|arrange\s+a\s+call", re.I)
YES = re.compile(r"^\s*(?:(?:just|well|so|um+|uh+|oh|then)[,]?\s+)*"
                 r"(yes|yeah|yep|yup|sure|please|ok(ay)?|alright|all\s+right|go\s+ahead|that\s+would\s+be|"
                 r"that'?d\s+be|sounds\s+good|definitely|absolutely|of\s+course)\b", re.I)
NO = re.compile(r"\b(no|nope|not\s+now|don'?t|later)\b", re.I)

DIGIT_WORDS = {"zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
               "six": "6", "seven": "7", "eight": "8", "nine": "9"}

HOURS = "They're available 8 AM to 6 PM Central Time, Monday to Friday."     # kb/01-about.md
ASK_PHONE = "Sure, I can have our team call you back. What's the best phone number to reach you?"
NO_PHONE_ACCOUNT = ("No problem. I've asked our team to get back to you using the details on your account. "
                    f"{HOURS} Is there anything else I can help with?")
NO_PHONE_GUEST = ("No problem. I've noted your request, and you can also reach our client service line at "
                  "5 1 2, 5 5 5, 0 1 4 2. Is there anything else I can help with?")


def wants_callback(text: str, last_said: str) -> bool:
    """An explicit request, or a short yes when the agent's LAST sentence offered the team
    ("...Would you like me to connect you with the team?"), not an offer made earlier in the answer."""
    if REQUEST.search(text):
        return True
    sentences = re.split(r"(?<=[.!?])\s+", (last_said or "").strip())
    words = re.findall(r"[A-Za-z']+", text)
    return bool(OFFER.search(sentences[-1])) and bool(YES.search(text)) and not NO.search(text) and len(words) <= 8


def parse_phone(text: str) -> str | None:
    """'512 555 0142', '(512) 555-0142', 'five one two, five five five, oh one four two',
    'double five' -> '(512) 555-0142'. 7 to 15 digits, else None."""
    digits, words = [], re.findall(r"\d+|[a-z]+", text.lower())
    i = 0
    while i < len(words):
        w = words[i]
        if w.isdigit():
            digits.append(w)
        elif w in DIGIT_WORDS:
            digits.append(DIGIT_WORDS[w])
        elif w in ("double", "triple") and i + 1 < len(words) and words[i + 1] in DIGIT_WORDS:
            digits.append(DIGIT_WORDS[words[i + 1]] * (2 if w == "double" else 3))
            i += 1
        i += 1
    d = "".join(digits)
    if not 7 <= len(d) <= 15:
        return None
    if len(d) == 11 and d[0] == "1":
        d = d[1:]
    if len(d) == 10:
        return f"({d[:3]}) {d[3:6]}-{d[6:]}"
    return d


def spoken_phone(phone: str) -> str:
    """'(512) 555-0142' -> '5 1 2, 5 5 5, 0 1 4 2': the voice reads it digit by digit."""
    groups = re.findall(r"\d+", phone)
    return ", ".join(" ".join(g) for g in groups)


def confirm(phone: str) -> str:
    return (f"Thanks. I've asked our team to call you back at {spoken_phone(phone)}. {HOURS} "
            "Is there anything else I can help with?")
