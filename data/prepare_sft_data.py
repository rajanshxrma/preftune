"""Build the SFT training data from HuggingFaceH4/no_robots.

no_robots is a real, human-written instruction/response dataset (Hugging
Face H4 team, 2023) -- not model-generated -- released under an open
license for exactly this kind of fine-tuning experiment. We take a small,
length-filtered, single-turn subset so a LoRA SFT pass over it finishes in
a reasonable time on an M1.

Output: data/sft/{train,valid,test}.jsonl in mlx_lm "chat" format, i.e.
one {"messages": [...]} object per line, ready for `mlx_lm.lora --data`.
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

SYSTEM_PROMPT = "You are a helpful assistant."

# Categories dropped because they are either very long-form (Chat, Coding)
# or not a good fit for a single-turn instruction/response LoRA pass at
# this scale.
EXCLUDE_CATEGORIES = {"Coding", "Chat"}

MAX_PROMPT_CHARS = 800
MAX_RESPONSE_CHARS = 800

N_TRAIN = 500
N_VALID = 60
N_TEST = 60

SEED = 42


def build(out_dir: Path) -> None:
    ds = load_dataset("HuggingFaceH4/no_robots", split="train")

    candidates = []
    for row in ds:
        messages = row["messages"]
        if len(messages) != 2:
            continue
        if row.get("category") in EXCLUDE_CATEGORIES:
            continue
        user_msg, asst_msg = messages
        if user_msg["role"] != "user" or asst_msg["role"] != "assistant":
            continue
        if len(user_msg["content"]) > MAX_PROMPT_CHARS:
            continue
        if not (10 <= len(asst_msg["content"]) <= MAX_RESPONSE_CHARS):
            continue
        candidates.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg["content"]},
                    {"role": "assistant", "content": asst_msg["content"]},
                ],
                "category": row.get("category", "unknown"),
            }
        )

    rng = random.Random(SEED)
    rng.shuffle(candidates)

    needed = N_TRAIN + N_VALID + N_TEST
    if len(candidates) < needed:
        raise SystemExit(
            f"only found {len(candidates)} eligible examples, need {needed}"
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
                f.write(json.dumps({"messages": row["messages"]}) + "\n")
        print(f"wrote {len(rows)} examples -> {path}")

    cat_counts = {}
    for row in picked:
        cat_counts[row["category"]] = cat_counts.get(row["category"], 0) + 1
    print("category distribution:", cat_counts)
    print(f"eligible pool size before sampling: {len(candidates)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir", type=Path, default=Path(__file__).parent / "sft"
    )
    args = parser.parse_args()
    build(args.out_dir)
