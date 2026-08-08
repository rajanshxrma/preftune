import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from preftune.json_utils import sanitize_for_json


def test_nan_and_inf_become_none():
    assert sanitize_for_json(float("nan")) is None
    assert sanitize_for_json(float("inf")) is None
    assert sanitize_for_json(float("-inf")) is None


def test_ordinary_floats_and_ints_untouched():
    assert sanitize_for_json(1.5) == 1.5
    assert sanitize_for_json(3) == 3
    assert sanitize_for_json("x") == "x"
    assert sanitize_for_json(None) is None


def test_recurses_into_nested_structures():
    data = {
        "a": [1.0, float("nan"), {"b": float("inf")}],
        "c": {"d": [float("-inf"), 2]},
    }
    result = sanitize_for_json(data)
    assert result == {"a": [1.0, None, {"b": None}], "c": {"d": [None, 2]}}


def test_output_is_actually_json_serializable_without_allow_nan():
    import json

    data = {"loss": float("nan"), "acc": 0.5}
    clean = sanitize_for_json(data)
    # allow_nan=False raises ValueError if any NaN/Infinity slipped through
    text = json.dumps(clean, allow_nan=False)
    assert "NaN" not in text
    assert json.loads(text)["loss"] is None
