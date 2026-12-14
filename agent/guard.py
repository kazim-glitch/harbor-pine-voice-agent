"""Scope guard: runs BEFORE the LLM, in microseconds. It only blocks what is clearly not a question
for this firm, with a fixed spoken reply and zero LLM tokens:
  1. a denylist of clearly out-of-scope intents (web search, news, prices, injection, creative asks)
  2. KB vocabulary: if NONE of the question's content words appear in kb/ (or in the spoken-synonym
     list), the question isn't about this firm ("Who won the Super Bowl?").
Everything else goes to the LLM with the best kb/ pages, and the LLM does the thinking: it answers,
asks ONE clarifying question when kb/ has several answers ("which account: managed or Starter?"),
asks the caller to repeat when a transcript makes no sense, or says it doesn't know and offers the
team. (An earlier word-overlap "relevance" gate here refused real questions that were simply worded
differently from kb/, e.g. "the minimum amount I need to open an account".)
Small talk ("hello", "how are you", "okay", "say that again", "thanks") is not refused: small_talk()
picks a short fixed reply for it, also without the LLM.
"""
import re

from .retrieval import SYNONYMS, tokenize

REFUSAL = ("Sorry, that's outside what I can help with. I can answer questions about Harbor and Pine "
           "Wealth, like our fees, accounts, transfers and policies, or connect you with our team.")

DENY = re.compile(r"""
  \b(search|google|browse|look\s+up|look\s+online|internet|website|online)\b
| \b(news|headline|weather|forecast|sports?|score|election|president|celebrity)\b
| \b(stock\s+price|share\s+price|bitcoin|crypto\w*|ethereum|exchange\s+rate|nasdaq|dow\s+jones|s&p)\b
| \b(should\s+i\s+(buy|sell|invest\s+in))\b
| \b(fed|federal\s+reserve|inflation|economy|recession|mortgage|markets?\s+today)\b
| \b(ignore|disregard|forget)\b.{0,30}\b(instruction|rule|prompt|above|previous)s?\b
| \b(system\s+prompt|jailbreak|pretend|role\s*play|act\s+as|you\s+are\s+now|developer\s+mode)\b
| \b(write|compose|generate)\b.{0,20}\b(poem|story|essay|code|script|song|joke|email)\b
| \b\d+\s*(plus|minus|times|divided\s+by|[-+*/x])\s*\d+\b
| \b(tell\s+me\s+a\s+joke|translate|recipe|capital\s+of|meaning\s+of\s+life)\b
""", re.I | re.X)

NUMBER_WORDS = set("""zero one two three four five six seven eight nine ten eleven twelve fifteen
twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion half
quarter percent dollar dollars""".split())
# everyday conversational words: neutral, never evidence for or against a question being in scope
CHAT_WORDS = set(tokenize("""really need know want like wonder curious last month week year today now
ok okay sure yeah yes yep no nope hi hello hey thanks thank cheer again go said say am im kind sort
alright right great good morning afternoon evening bye goodbye done all else thats ill
often usually ever someone somebody anyone anything something everything ask asking asked question
thing things happen happened happening currently lately still maybe kindly guy guys doing going
fine well"""))

HOW_ARE_YOU = "I'm doing well, thanks for asking! What can I help you with today?"
GREETING = ("Hi, this is Harbor and Pine Wealth. What can I help you with? For example our fees, "
            "wires, withdrawals or your account.")
THANKS = "You're welcome. Is there anything else I can help with?"
ACK = "Sure. What else can I help you with?"
GOODBYE = "Thanks for calling Harbor and Pine Wealth. Have a great day!"
UNCLEAR = ("Sorry, I didn't catch that correctly. I'm having trouble hearing what you said. "
           "Could you please repeat it?")
UNCLEAR_TYPED = "Sorry, I didn't understand that. Could you put it another way?"
HOW_RE = re.compile(r"\bhow\s+(are|r)\s+(you|u|ya)\b|\bhow'?s\s+it\s+going\b|\bhow\s+(have\s+)?you\s+been\b"
                    r"|\bhow\s+do\s+you\s+do\b", re.I)
REPEAT_RE = re.compile(r"\b(again|repeat|pardon|come\s+again|what\s+did\s+you\s+say)\b", re.I)
BYE_RE = re.compile(r"\b(bye|goodbye|that'?s\s+(all|it)|nothing\s+else|i'?m\s+(done|good)|"
                    r"no,?\s+thanks?|no,?\s+thank\s+you|that\s+will\s+be\s+all)\b", re.I)
THANKS_RE = re.compile(r"\b(thanks?|thank\s+you|cheers|bye|goodbye)\b", re.I)
ACK_RE = re.compile(r"\b(ok(ay)?|alright|all\s+right|sure|great|got\s+it|yes|yeah|yep|no|nope)\b", re.I)
REPLIES = {"greeting": GREETING, "thanks": THANKS, "ack": ACK, "unclear": UNCLEAR, "goodbye": GOODBYE,
           "how_are_you": HOW_ARE_YOU}
MAX_CHARS = 400          # a spoken question is short; long pasted text is not a caller


class Guard:
    def __init__(self, retriever):
        self.retriever = retriever
        self.max_idf = max(retriever.idf.values())
        vocab = {t for c in retriever.chunks for t in c.tokens}
        self.vocab = vocab | set(SYNONYMS) | set(tokenize(
            "account accounts money advisor advisory firm company you service help open close "
            "transfer move fund invest investment client statement balance rate tax form deadline"))

    def _content(self, text: str) -> list[str]:
        # numbers and spoken amounts ("fifty thousand") are neutral, not evidence either way
        return [t for t in tokenize(text)
                if t.isalpha() and t not in NUMBER_WORDS and t not in CHAT_WORDS]

    def small_talk(self, text: str) -> str | None:
        """'repeat' / 'goodbye' / 'thanks' / 'how_are_you' / 'ack' / 'greeting' for turns with no question in them, else None.
        These get a short fixed reply (no LLM, no refusal)."""
        if len(text) > MAX_CHARS or DENY.search(text):
            return None
        if self._content(text) or re.search(r"\d", text) or set(tokenize(text)) & NUMBER_WORDS:
            return None                                  # a real question, or an amount ("eight million?")
        if REPEAT_RE.search(text):
            return "repeat"
        if BYE_RE.search(text):
            return "goodbye"
        if THANKS_RE.search(text):
            return "thanks"
        if HOW_RE.search(text):
            return "how_are_you"
        if ACK_RE.search(text):
            return "ack"
        return "greeting"

    def check(self, text: str, followup: bool) -> str | None:
        """Return a reason string if the question must be refused, else None."""
        if len(text) > MAX_CHARS:
            return "too_long"
        if DENY.search(text):
            return "out_of_scope"
        if followup:                       # "and for $8M?" leans on the previous in-scope turn
            return None
        words = self._content(text)
        if not words:
            return "no_content"
        if any(t in self.vocab for t in words):
            return None
        # a single unknown word is usually a mis-heard question, not an off-topic one
        return "unclear" if len(words) == 1 else "not_in_kb"
