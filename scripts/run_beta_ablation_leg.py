#!/usr/bin/env python3
"""Run ONE beta-ablation leg (train a short DPO run at a single beta value,
then measure held-out preference accuracy) and print a single JSON line.

This is deliberately a separate process per beta value, invoked by
scripts/run_eval.py via subprocess, rather than a loop inside one Python
process. An earlier version looped over betas in-process and reliably hung
partway through the second or third leg -- MLX/Metal buffers from the
previous leg's model + optimizer weren't being freed between iterations
(likely a reference cycle keeping them alive despite `del` + going out of
scope), and memory climbed leg over leg until the machine started
thrashing. A fresh OS process per leg sidesteps that entirely: process
exit is a hard guarantee that everything is freed, which no in-process
cleanup call actually is.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from preftune.data import load_jsonl
from preftune.dpo import DPOTrainingArgs, train_dpo
from preftune.eval import preference_accuracy
from preftune.json_utils import sanitize_for_json
from preftune.lora_config import load_dpo_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpo-config", type=Path, default=Path("configs/dpo_config.yaml"))
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    cfg = load_dpo_config(args.dpo_config)
    train_records = load_jsonl(Path(cfg["data_dir"]) / "train.jsonl")
    val_records = load_jsonl(Path(cfg["data_dir"]) / "valid.jsonl")
    test_records = load_jsonl(Path(cfg["data_dir"]) / "test.jsonl")

    ref_model, tokenizer = load(cfg["base_model"])
    ref_model.freeze()
    policy_model, _ = load(cfg["base_model"])
    policy_model.freeze()
    linear_to_lora_layers(policy_model, cfg["num_layers"], cfg["lora_parameters"])

    train_args = DPOTrainingArgs(
        iters=args.iters,
        batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        beta=args.beta,
        max_seq_length=cfg.get("max_seq_length", 256),
        steps_per_report=max(1, args.iters // 3),
        steps_per_eval=args.iters,
        val_batches=cfg.get("val_batches", 8),
        seed=cfg.get("seed", 42),
    )

    history = train_dpo(policy_model, ref_model, tokenizer, train_records, val_records, train_args)
    final = history[-1] if history else None

    eval_result = preference_accuracy(policy_model, tokenizer, test_records)

    result = {
        "beta": args.beta,
        "iters": args.iters,
        "final_train_reward_accuracy": final.reward_accuracy if final else None,
        "final_train_reward_margin": final.reward_margin if final else None,
        "held_out_test_accuracy": eval_result.accuracy,
        "held_out_test_mean_margin": eval_result.mean_margin,
    }
    print("PREFTUNE_ABLATION_RESULT=" + json.dumps(sanitize_for_json(result)))


if __name__ == "__main__":
    main()
