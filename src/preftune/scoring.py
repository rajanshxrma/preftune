"""Heuristic scoring of generated text along the "directness" preference
dimension that shows up in the orca_dpo_pairs training data (see
data/prepare_dpo_data.py's module docstring): chosen responses tend to
answer directly, rejected responses tend to open with conversational
filler before getting to the answer.

This is a secondary, human-auditable check alongside the primary metric
(DPO preference accuracy on held-out pairs, in preftune/eval.py) -- not a
replacement for it. It is a plain heuristic, not an LLM judge, so it is
honest about only measuring one narrow, legible thing: does the response
open with filler.

Pure Python, no mlx dependency, so it runs in CI.
"""

from __future__ import annotations

import re

# Phrases that show up repeatedly in the "rejected" (GPT-3.5-style)
# responses in orca_dpo_pairs, anchored to the start of the response
# (case-insensitive, allowing a little leading whitespace/punctuation).
FILLER_OPENERS = [
    r"sure[,!]",
    r"of course[,!]",
    r"certainly[,!]",
    r"i'd be happy to",
    r"i would be happy to",
    r"great question",
    r"here(?:'s| is) (?:the|an|a|my)",
    r"as an ai( language model)?",
    r"let me",
]

_FILLER_RE = re.compile(
    r"^\s*(?:" + "|".join(FILLER_OPENERS) + r")", re.IGNORECASE
)

# Trailing sections that pad out an answer after it's already been given.
TRAILING_PATTERNS = [
    r"\n\s*explanation:",
    r"\n\s*note:",
    r"i hope this helps",
]
_TRAILING_RE = re.compile("|".join(TRAILING_PATTERNS), re.IGNORECASE)


def has_filler_opener(text: str) -> bool:
    """True if `text` opens with a stock conversational preamble."""
    return bool(_FILLER_RE.search(text))


def has_trailing_padding(text: str) -> bool:
    """True if `text` has a stock trailing filler section."""
    return bool(_TRAILING_RE.search(text))


def directness_score(text: str) -> float:
    """1.0 = no filler opener and no trailing padding, 0.0 = both present.

    0.5 if exactly one of the two is present. This is a coarse, 3-value
    heuristic on purpose -- it is meant to be readable and auditable, not
    a fine-grained reward model.
    """
    penalties = int(has_filler_opener(text)) + int(has_trailing_padding(text))
    return 1.0 - penalties / 2.0


def mean_directness(texts: list[str]) -> float:
    if not texts:
        raise ValueError("texts must be non-empty")
    return sum(directness_score(t) for t in texts) / len(texts)
