import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from preftune.data import (
    build_dpo_prompt_messages,
    build_sft_messages,
    iter_dpo_batches,
    load_jsonl,
    tokenize_pair,
    validate_dpo_record,
    validate_sft_record,
)


def test_build_sft_messages_shape():
    msgs = build_sft_messages("what is 2+2", "4")
    assert msgs[0]["role"] == "system"
    assert msgs[1] == {"role": "user", "content": "what is 2+2"}
    assert msgs[2] == {"role": "assistant", "content": "4"}


def test_build_sft_messages_rejects_empty():
    with pytest.raises(ValueError):
        build_sft_messages("", "4")
    with pytest.raises(ValueError):
        build_sft_messages("what is 2+2", "   ")


def test_build_dpo_prompt_messages_has_no_assistant_turn():
    msgs = build_dpo_prompt_messages("hello")
    assert all(m["role"] != "assistant" for m in msgs)


def test_validate_sft_record_accepts_well_formed():
    validate_sft_record(
        {
            "messages": [
                {"role": "system", "content": "x"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        }
    )


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"messages": []},
        {"messages": [{"role": "user", "content": "hi"}]},
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": ""},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "user", "content": "hi again"},
            ]
        },
    ],
)
def test_validate_sft_record_rejects_malformed(record):
    with pytest.raises(ValueError):
        validate_sft_record(record)


def test_validate_dpo_record_accepts_well_formed():
    validate_dpo_record({"prompt": "p", "chosen": "a", "rejected": "b"})


@pytest.mark.parametrize(
    "record",
    [
        {"chosen": "a", "rejected": "b"},
        {"prompt": "p", "rejected": "b"},
        {"prompt": "p", "chosen": "a"},
        {"prompt": "p", "chosen": "", "rejected": "b"},
        {"prompt": "p", "chosen": "same", "rejected": "same"},
    ],
)
def test_validate_dpo_record_rejects_malformed(record):
    with pytest.raises(ValueError):
        validate_dpo_record(record)


def test_load_jsonl_roundtrip(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n')
    rows = load_jsonl(path)
    assert rows == [{"a": 1}, {"a": 2}]


class _FakeTokenizer:
    """Minimal stand-in for mlx_lm's TokenizerWrapper, word-level 'tokens'."""

    eos_token_id = 999

    def apply_chat_template(self, messages, add_generation_prompt=True):
        # one fake token id per word across all messages, offset by 1000
        words = " ".join(m["content"] for m in messages).split()
        return [1000 + i for i in range(len(words))]

    def encode(self, text):
        words = text.split()
        return [2000 + i for i in range(len(words))]


def test_tokenize_pair_prompt_len_and_eos():
    tok = _FakeTokenizer()
    ids, prompt_len = tokenize_pair(tok, "hello there", "a b c", max_len=1000)
    prompt_ids = tok.apply_chat_template(
        build_dpo_prompt_messages("hello there"), add_generation_prompt=True
    )
    assert prompt_len == len(prompt_ids)
    assert ids[:prompt_len] == prompt_ids
    assert ids[-1] == tok.eos_token_id
    # response region (excluding eos) should be the encoded response
    assert ids[prompt_len:-1] == tok.encode("a b c")


def test_tokenize_pair_truncates_to_max_len():
    tok = _FakeTokenizer()
    ids, prompt_len = tokenize_pair(
        tok, "hello there", "a b c d e f g h", max_len=5
    )
    assert len(ids) == 5
    assert prompt_len <= 5


def test_iter_dpo_batches_drops_remainder():
    pairs = [{"i": i} for i in range(10)]
    batches = list(iter_dpo_batches(pairs, batch_size=3))
    assert len(batches) == 3
    assert all(len(b) == 3 for b in batches)


def test_iter_dpo_batches_shuffle_is_deterministic_per_seed():
    pairs = [{"i": i} for i in range(10)]
    a = list(iter_dpo_batches(pairs, batch_size=3, shuffle_seed=7))
    b = list(iter_dpo_batches(pairs, batch_size=3, shuffle_seed=7))
    assert a == b
