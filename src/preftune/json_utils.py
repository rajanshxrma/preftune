"""JSON serialization helper that keeps NaN/Infinity out of committed
result files.

Python's json module accepts float("nan") by default and writes it as the
bare (non-standard, RFC 8259-invalid) token `NaN`, which most non-Python
JSON parsers reject. Real training runs can genuinely produce NaN losses
(see results/report.json's beta=0.5 ablation leg, which diverged) -- we
want to keep reporting that honestly, just as valid JSON `null` instead of
an invalid token.
"""

from __future__ import annotations

import math
from typing import Any


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace NaN/Infinity floats with None."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    return obj
