"""Token estimation + context budget guard (cluster 1.1).

The estimator is deliberately simple and labelled an estimate: real counts
come from the provider's usage field when available. The point of Day 1 is
the budget discipline — every component (system, history, retrieved chunks)
has a token allowance, and history is compacted before the window fills,
not after it errors.
"""
from __future__ import annotations

import re

# Rough chars-per-token by script. English BPE averages ~4 chars/token;
# Tamil/Hindi script fragments far more on English-centric tokenizers,
# often near or below 1 char/token. These constants exist to make that
# cost visible in logs; replace with provider usage for billing truth.
_TAMIL = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    tamil = len(_TAMIL.findall(text))
    devanagari = len(_DEVANAGARI.findall(text))
    other = len(text) - tamil - devanagari
    return max(1, round(other / 4 + tamil / 1.0 + devanagari / 1.5))


def estimate_messages(messages: list[dict]) -> int:
    # ~4 tokens overhead per message for role/formatting tokens.
    return sum(estimate_tokens(m["content"]) + 4 for m in messages)


class ContextBudget:
    """Token allowances per component; history compacts to fit its slice."""

    def __init__(self, window: int = 32_000, system: int = 1_000,
                 retrieved: int = 4_000, max_output: int = 1_000):
        self.window = window
        self.system = system
        self.retrieved = retrieved
        self.max_output = max_output

    @property
    def history_allowance(self) -> int:
        return self.window - self.system - self.retrieved - self.max_output

    def fit_history(self, history: list[dict]) -> tuple[list[dict], bool]:
        """Drop oldest turns until history fits; report if compaction ran.

        Day 1 strategy is truncation with a summary placeholder. Day 2
        replaces the placeholder with a real summariser + structured facts
        kept verbatim in state (see guide cluster 2.3).
        """
        allowance = self.history_allowance
        if estimate_messages(history) <= allowance:
            return history, False
        kept: list[dict] = []
        used = 0
        for msg in reversed(history):
            cost = estimate_tokens(msg["content"]) + 4
            if used + cost > allowance:
                break
            kept.append(msg)
            used += cost
        kept.reverse()
        dropped = len(history) - len(kept)
        placeholder = {
            "role": "system",
            "content": f"[Earlier conversation compacted: {dropped} messages omitted "
                       "to fit the context budget.]",
        }
        return [placeholder, *kept], True
