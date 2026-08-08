"""Build the DPO preference-pair data from Intel/orca_dpo_pairs.

orca_dpo_pairs is a real, public preference dataset: each row is a prompt
with a "chosen" and a "rejected" completion, originally curated by
comparing GPT-4 vs GPT-3.5 responses on OpenOrca-style instruction
prompts. We do not invent or hand-write these preference pairs.

A striking, honest pattern in this dataset (visible once you read a few
rows) is that "chosen" responses tend to be terse and answer directly,
while "rejected" responses tend to pad the answer with conversational
filler ("Sure, I'd be happy to help!", "Here is the answer:", trailing
"Explanation:" sections). That gives us a legible preference dimension
("directness / no filler preamble") to check DPO against later, instead
of a vague "better response" notion we can't verify.

We filter down to short pairs (so a 0.5B model on an M1 can train on them
in a reasonable time), and split into train / valid / test where test is
never used in training or LoRA hyperparameter selection -- it exists only
to measure preference accuracy before vs. after DPO.

Output: data/dpo/{train,valid,test}.jsonl, one
{"prompt": ..., "chosen": ..., "rejected": ...} object per line.
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

MAX_PROMPT_CHARS = 800
MAX_RESPONSE_CHARS = 700

N_TRAIN = 200
N_VALID = 30
N_TEST = 40

SEED = 42


def build(out_dir: Path) -> None:
    ds = load_dataset("Intel/orca_dpo_pairs", split="train")

    candidates = []
    seen_questions = set()
    for row in ds:
        if row["system"] != "":
            continue
        q, c, r = row["question"], row["chosen"], row["rejected"]
        if not (1 <= len(q) <= MAX_PROMPT_CHARS):
            continue
        if not (1 <= len(c) <= MAX_RESPONSE_CHARS):
            continue
        if not (1 <= len(r) <= MAX_RESPONSE_CHARS):
            continue
        if c.strip() == r.strip():
            continue
        if q in seen_questions:
            continue
        seen_questions.add(q)
        candidates.append({"prompt": q, "chosen": c.strip(), "rejected": r.strip()})

    rng = random.Random(SEED)
    rng.shuffle(candidates)

    needed = N_TRAIN + N_VALID + N_TEST
    if len(candidates) < needed:
        raise SystemExit(
            f"only found {len(candidates)} eligible pairs, need {needed}"
        )

    picked = candidates[:needed]
    splits = {
        "train": picked[:N_TRAIN],
        "valid": picked[N_TRAIN : N_TRAIN + N_VALID],
        "test": picked[N_TRAIN + N_VALID : N_TRAIN + N_VALID + N_TEST],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        path = out_dir / f"{split_name}.jsonl"
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {len(rows)} pairs -> {path}")

    print(f"eligible pool size before sampling: {len(candidates)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir", type=Path, default=Path(__file__).parent / "dpo"
    )
    args = parser.parse_args()
    build(args.out_dir)
