"""What the agent says without being asked (the call opening) and the sample questions shown in
the UI. Fixed text, so none of it costs LLM tokens or adds latency."""
from datetime import datetime


# End of call: one spoken rating question, stored with the call (agent/calls.py).
RATE_ASK = ("Thanks for calling Harbor and Pine Wealth. Before you go, how would you rate this call, "
            "from one to five?")
RATED = "Thank you, that really helps. Have a great day!"
NOT_RATED = "No problem. Thanks for calling, have a great day!"
# Call limits (config.CALL_MAX_*, IDLE_*): fixed lines, never the LLM.
LIMIT_BYE = ("We've reached the limit for this call, so I'll need to end it here. Our team can help with "
             "anything else. Thanks for calling Harbor and Pine Wealth, goodbye!")
TIME_WARNING = "Just so you know, we have about a minute left on this call."
STILL_THERE = "Are you still there?"
IDLE_BYE = ("I haven't heard anything for a while, so I'll end the call here. Thanks for calling Harbor "
            "and Pine Wealth, goodbye!")


def opening(now: datetime | None = None, name: str | None = None) -> str:
    h = (now or datetime.now()).hour
    part = "morning" if h < 12 else "afternoon" if h < 17 else "evening"
    first = (name or "").split()[0].capitalize() if (name or "").strip() else ""
    hello = f"Good {part} {first}" if first else f"Good {part}"
    return (f"{hello}, thanks for calling Harbor and Pine Wealth. I can help with our fees, "
            "accounts, wires and withdrawals, retirement questions and office hours. "
            "What can I help you with today?")


# (topic, question, what the answer should say, source page). Every one is answered from kb/;
# tests/test_agent.py::test_sample_questions checks each routes to its page.
SAMPLES = [
    ("Fees", "What's your advisory fee on $2 million?", "$16,000 a year (2026 tiers)", "03"),
    ("Fees", "And for $8 million?", "$52,000 a year, as a follow-up", "03"),
    ("Fees", "How are fees billed?", "Quarterly, in advance", "03"),
    ("Fees", "What was the fee schedule in 2025?", "1.00% / 0.75%, now superseded", "02"),
    ("Accounts", "What's the minimum to open a managed account?", "$250,000", "04"),
    ("Accounts", "Do you have anything for smaller accounts?", "Starter Portfolio from $25,000", "04"),
    ("Accounts", "What documents do I need to open an account?", "Photo ID, statements, agreement, W-9", "10"),
    ("Accounts", "How long does onboarding take?", "7 to 10 business days", "10"),
    ("Money", "What's the cutoff for a same-day wire?", "2:00 PM Central", "05"),
    ("Money", "Can I change my wire instructions by email?", "No: signed form and a callback", "05"),
    ("Money", "How long do withdrawals take to settle?", "3 business days", "06"),
    ("Money", "How much tax is withheld from an IRA distribution?", "10% by default, form HP-12", "06"),
    ("Retirement", "When will my RMD be processed?", "By 10 Dec if the form is in by 30 Nov", "07"),
    ("Retirement", "What's the deadline for a Roth conversion?", "15 December", "08"),
    ("Retirement", "Do you do tax-loss harvesting?", "Weekly reviews for accounts over $100k", "09"),
    ("Service", "What are your hours?", "8 AM to 6 PM Central, Mon to Fri", "01"),
    ("Service", "Are you open on Christmas Eve?", "Closed 24 December", "16"),
    ("Service", "Who is the lead advisor in Denver?", "Miguel Chen, CFA", "12"),
    ("Service", "How often will I get a review?", "Quarterly over $1M, otherwise twice a year", "13"),
    ("Service", "I'm locked out of the portal, what now?", "Locked 30 min after 5 failed tries", "14"),
    ("Service", "What does the cash sweep pay?", "3.10% APY", "19"),
    ("Service", "What's the minimum for the private credit fund?", "$100,000, accredited only", "20"),
    ("Service", "Do you pay for referrals?", "No, a thank-you note instead", "17"),
    ("Service", "How do I file a complaint?", "Logged in 1 day, answered in 10", "18"),
]

# Chips under the conversation: a few good first questions.
SUGGESTED = [q for _, q, _, _ in SAMPLES if q in {
    "What's your advisory fee on $2 million?", "What's the cutoff for a same-day wire?",
    "How long do withdrawals take to settle?", "What's the minimum to open a managed account?",
    "When will my RMD be processed?", "Are you open on Christmas Eve?", "What does the cash sweep pay?"}]
