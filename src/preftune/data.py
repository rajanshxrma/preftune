"""Data loading and formatting helpers shared by the SFT and DPO stages.

Everything in this module is pure Python (no mlx / mlx_lm import) so it can
be exercised by CI on GitHub's Linux runners, which have no Apple Silicon
and cannot import mlx. The one exception is `tokenize_pair`, which takes a
tokenizer object as an argument rather than importing mlx_lm itself --
tests can pass a small fake tokenizer to exercise the logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

SYSTEM_PROMPT = "You are a helpful assistant."


def load_jsonl(path: str | Path) -> list[dict]:
    """Read a .jsonl file into a list of dicts."""
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_sft_messages(
    prompt: str, response: str, system: str = SYSTEM_PROMPT
) -> list[dict[str, str]]:
    """Build the chat message list mlx_lm's `chat` data format expects."""
    if not prompt.strip() or not response.strip():
        raise ValueError("prompt and response must be non-empty")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]


def build_dpo_prompt_messages(
    prompt: str, system: str = SYSTEM_PROMPT
) -> list[dict[str, str]]:
    """Build the (prompt-only) chat messages used to render the DPO prompt.

    `add_generation_prompt=True` is applied by the caller when rendering
    with the real tokenizer; this function only builds the message list.
    """
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]


def validate_sft_record(record: dict[str, Any]) -> None:
    """Raise ValueError if `record` isn't a well-formed SFT chat record."""
    if "messages" not in record:
        raise ValueError("SFT record missing 'messages' key")
    messages = record["messages"]
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("SFT record 'messages' must have at least 2 turns")
    roles = [m.get("role") for m in messages]
    if roles[-1] != "assistant":
        raise ValueError("SFT record's final message must be from 'assistant'")
    for m in messages:
        if not m.get("content", "").strip():
            raise ValueError("SFT record has an empty message")


def validate_dpo_record(record: dict[str, Any]) -> None:
    """Raise ValueError if `record` isn't a well-formed DPO preference pair."""
    for key in ("prompt", "chosen", "rejected"):
        if key not in record:
            raise ValueError(f"DPO record missing '{key}' key")
        if not str(record[key]).strip():
            raise ValueError(f"DPO record has an empty '{key}'")
    if record["chosen"].strip() == record["rejected"].strip():
        raise ValueError("DPO record has identical chosen and rejected responses")


def tokenize_pair(
    tokenizer,
    prompt: str,
    response: str,
    max_len: int,
    system: str = SYSTEM_PROMPT,
) -> tuple[list[int], int]:
    """Tokenize a (prompt, response) pair into a single sequence.

    Returns (token_ids, prompt_len) where token_ids = prompt_ids +
    response_ids + [eos], truncated to max_len, and prompt_len is the
    number of leading tokens that belong to the prompt (i.e. the region
    that should be excluded from the completion loss / log-prob).

    `tokenizer` must provide `apply_chat_template(messages,
    add_generation_prompt=True)` and `encode(text)`, plus an
    `eos_token_id` attribute -- this matches both mlx_lm's TokenizerWrapper
    and simple test doubles.
    """
    prompt_ids = tokenizer.apply_chat_template(
        build_dpo_prompt_messages(prompt, system=system),
        add_generation_prompt=True,
    )
    response_ids = tokenizer.encode(response)
    eos = [tokenizer.eos_token_id]
    full = list(prompt_ids) + list(response_ids) + eos
    prompt_len = len(prompt_ids)
    if len(full) > max_len:
        full = full[:max_len]
        prompt_len = min(prompt_len, max_len)
    return full, prompt_len


def iter_dpo_batches(
    pairs: list[dict], batch_size: int, shuffle_seed: int | None = None
) -> Iterable[list[dict]]:
    """Yield fixed-size batches of preference-pair records (drops remainder)."""
    import random

    idx = list(range(len(pairs)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(idx)
    for i in range(0, len(idx) - batch_size + 1, batch_size):
        yield [pairs[j] for j in idx[i : i + batch_size]]
