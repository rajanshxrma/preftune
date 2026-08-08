"""Config parsing / validation for the DPO LoRA stage.

Stage 1 (SFT) uses mlx_lm's own `mlx_lm.lora` CLI and its own config
validation, driven by configs/sft_lora_config.yaml. Stage 2 (DPO) is our
own training loop (src/preftune/dpo.py) and needs its own config schema,
validated here. This module is pure Python (no mlx import) so it can run
in CI on GitHub's Linux runners.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = {
    "base_model",
    "sft_adapter_path",
    "data_dir",
    "num_layers",
    "lora_parameters",
    "batch_size",
    "iters",
    "learning_rate",
    "beta",
    "adapter_path",
}


def load_dpo_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    validate_dpo_config(cfg)
    return cfg


def validate_dpo_config(cfg: dict[str, Any]) -> None:
    """Raise ValueError on a malformed / out-of-range DPO config."""
    if not isinstance(cfg, dict):
        raise ValueError("config must be a mapping")

    missing = REQUIRED_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"config missing required keys: {sorted(missing)}")

    if not isinstance(cfg["num_layers"], int) or cfg["num_layers"] <= 0:
        raise ValueError("num_layers must be a positive int")

    lora = cfg["lora_parameters"]
    if not isinstance(lora, dict):
        raise ValueError("lora_parameters must be a mapping")
    for key in ("rank", "dropout", "scale"):
        if key not in lora:
            raise ValueError(f"lora_parameters missing '{key}'")
    if not isinstance(lora["rank"], int) or lora["rank"] <= 0:
        raise ValueError("lora_parameters.rank must be a positive int")
    if not (0.0 <= lora["dropout"] < 1.0):
        raise ValueError("lora_parameters.dropout must be in [0, 1)")
    if lora["scale"] <= 0:
        raise ValueError("lora_parameters.scale must be positive")

    if not isinstance(cfg["batch_size"], int) or cfg["batch_size"] <= 0:
        raise ValueError("batch_size must be a positive int")
    if not isinstance(cfg["iters"], int) or cfg["iters"] <= 0:
        raise ValueError("iters must be a positive int")
    if cfg["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")
    if cfg["beta"] <= 0:
        raise ValueError("beta (DPO temperature) must be positive")
