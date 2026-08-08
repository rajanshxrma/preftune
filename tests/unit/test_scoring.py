import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from preftune.scoring import (
    directness_score,
    has_filler_opener,
    has_trailing_padding,
    mean_directness,
)


@pytest.mark.parametrize(
    "text",
    [
        "Sure, I'd be happy to help! The answer is 4.",
        "Of course! Here's the answer: 4.",
        "Certainly, here is the answer.",
        "As an AI language model, I can tell you that...",
        "Let me help you with that.",
    ],
)
def test_detects_known_filler_openers(text):
    assert has_filler_opener(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "4.",
        "The answer is 4.",
        "Paris is the capital of France.",
        "athlete",
    ],
)
def test_direct_answers_have_no_filler(text):
    assert has_filler_opener(text) is False


def test_trailing_padding_detected():
    assert has_trailing_padding("4.\n\nExplanation: because 2+2=4") is True
    assert has_trailing_padding("4. I hope this helps!") is True
    assert has_trailing_padding("4.") is False


def test_directness_score_range_and_ordering():
    direct = "The answer is 4."
    one_penalty = "Sure! The answer is 4."
    both_penalties = "Sure! The answer is 4.\n\nExplanation: 2+2=4"

    assert directness_score(direct) == 1.0
    assert directness_score(one_penalty) == 0.5
    assert directness_score(both_penalties) == 0.0
    assert directness_score(direct) > directness_score(one_penalty) > directness_score(
        both_penalties
    )


def test_mean_directness_averages_scores():
    texts = ["The answer is 4.", "Sure! The answer is 4."]
    assert mean_directness(texts) == pytest.approx((1.0 + 0.5) / 2)


def test_mean_directness_rejects_empty_list():
    with pytest.raises(ValueError):
        mean_directness([])
