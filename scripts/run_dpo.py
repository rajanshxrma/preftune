#!/usr/bin/env python3
"""CLI entry point for stage 2 (DPO LoRA training).

Usage:
    python scripts/run_dpo.py --config configs/dpo_config.yaml

Requires that stage 1 (SFT) has already run and been fused into a dense
checkpoint at the config's `base_model` path -- see README Quickstart:
    mlx_lm.lora --config configs/sft_lora_config.yaml
    python -m mlx_lm fuse --model mlx-community/Qwen2.5-0.5B-bf16 \\
        --adapter-path adapters/sft --save-path models/sft_fused
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from preftune.data import load_jsonl
from preftune.dpo import DPOTrainingArgs, save_dpo_adapter, train_dpo
from preftune.lora_config import load_dpo_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/dpo_config.yaml"))
    cli_args = parser.parse_args()

    cfg = load_dpo_config(cli_args.config)
    print(f"loaded DPO config: {cfg}")

    print(f"loading reference model (frozen) from {cfg['base_model']}")
    ref_model, tokenizer = load(cfg["base_model"])
    ref_model.freeze()

    print(f"loading policy model from {cfg['base_model']} and applying fresh LoRA")
    policy_model, _ = load(cfg["base_model"])
    policy_model.freeze()
    linear_to_lora_layers(policy_model, cfg["num_layers"], cfg["lora_parameters"])

    data_dir = Path(cfg["data_dir"])
    train_records = load_jsonl(data_dir / "train.jsonl")
    val_records = load_jsonl(data_dir / "valid.jsonl")
    print(f"train pairs: {len(train_records)}, valid pairs: {len(val_records)}")

    args = DPOTrainingArgs(
        iters=cfg["iters"],
        batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        beta=cfg["beta"],
        max_seq_length=cfg.get("max_seq_length", 512),
        steps_per_report=cfg.get("steps_per_report", 10),
        steps_per_eval=cfg.get("steps_per_eval", 50),
        val_batches=cfg.get("val_batches", 8),
        seed=cfg.get("seed", 42),
    )

    history = train_dpo(
        policy_model,
        ref_model,
        tokenizer,
        train_records,
        val_records,
        args,
        log_path=Path("results/dpo_train_log.txt"),
    )

    adapter_path = Path(cfg["adapter_path"])
    save_dpo_adapter(policy_model, adapter_path, cfg["num_layers"], cfg["lora_parameters"])
    print(f"saved DPO adapter to {adapter_path}")
    print(f"final reward accuracy (train, last logged step): {history[-1].reward_accuracy:.3f}")


if __name__ == "__main__":
    main()
