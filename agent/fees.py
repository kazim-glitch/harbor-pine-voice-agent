"""Deterministic fee maths. The LLM is handed the result as a fact and never does arithmetic.

Schedules mirror kb/03-fees-2026.md (current) and kb/02-fees-2025.md (superseded).
If those files change, update the tables below (tests pin the expected numbers).
"""
import re

# (band upper bound in $, annual rate); None = no upper bound
SCHEDULE_2026 = [(1_000_000, 0.0090), (5_000_000, 0.0070), (None, 0.0050)]
SCHEDULE_2025 = [(1_000_000, 0.0100), (None, 0.0075)]
MIN_FEE_2026 = 3_000

_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "mil": 1e6, "million": 1e6,
         "b": 1e9, "bn": 1e9, "billion": 1e9}
_AMOUNT = re.compile(
    r"\$?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k|thousand|mm|m|mil|million|bn|b|billion)?\b",
    re.I)


def parse_amounts(text: str) -> list[float]:
    """'$8M', '8 million', '2.5m', '$750k', '$1,200,000' -> dollars. Ignores bare small numbers."""
    out = []
    for m in _AMOUNT.finditer(text):
        num = float(m.group(1).replace(",", ""))
        unit = (m.group(2) or "").lower()
        has_dollar = "$" in m.group(0)
        if unit:
            num *= _MULT[unit]
        elif not has_dollar and num < 10_000:
            continue  # "3 business days", "2025" etc. are not asset amounts
        if 2000 <= num <= 2100 and not has_dollar and not unit:
            continue  # years
        out.append(num)
    return out


def tiered_fee(aum: float, schedule=SCHEDULE_2026) -> tuple[float, list[tuple[float, float, float]]]:
    """Return (annual fee, [(amount_in_band, rate, fee_in_band), ...])."""
    lower, total, parts = 0.0, 0.0, []
    for upper, rate in schedule:
        top = aum if upper is None else min(aum, upper)
        if top > lower:
            amt = top - lower
            parts.append((amt, rate, amt * rate))
            total += amt * rate
        if upper is None or aum <= upper:
            break
        lower = upper
    return total, parts


def _money(x: float) -> str:
    return f"${x:,.0f}"


def fee_fact(aum: float, year: int = 2026) -> str:
    """One plain-English line the LLM can read out verbatim."""
    if year == 2025:
        fee, parts = tiered_fee(aum, SCHEDULE_2025)
        bands = " + ".join(f"{_money(f)} ({r*100:.2f}% on {_money(a)})" for a, r, f in parts)
        return (f"COMPUTED (superseded 2025 schedule) for {_money(aum)}: {bands} = "
                f"{_money(fee)} per year. Source: 02-fees-2025.md")
    fee, parts = tiered_fee(aum)
    bands = " + ".join(f"{_money(f)} ({r*100:.2f}% on {_money(a)})" for a, r, f in parts)
    note = ""
    if fee < MIN_FEE_2026:
        note = f" The minimum annual fee of {_money(MIN_FEE_2026)} applies, so the fee is {_money(MIN_FEE_2026)}."
        fee = MIN_FEE_2026
    return (f"COMPUTED (current 2026 schedule) for {_money(aum)}: {bands} = {_money(fee)} per year, "
            f"billed quarterly in advance at {_money(fee / 4)} per quarter.{note} "
            f"Effective rate {fee / aum * 100:.2f}%. Source: 03-fees-2026.md")


FEE_WORDS = re.compile(r"\b(fee|fees|cost|charge|charges|pay|billing|billed|expensive|price)\b", re.I)


def is_fee_question(text: str) -> bool:
    return bool(FEE_WORDS.search(text))


def wants_2025(text: str) -> bool:
    return bool(re.search(r"\b(2025|last year|previous|old|prior|superseded)\b", text, re.I))
