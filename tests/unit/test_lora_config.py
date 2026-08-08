import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from preftune.lora_config import load_dpo_config, validate_dpo_config

VALID_CFG = {
    "base_model": "mlx-community/Qwen2.5-0.5B-bf16",
    "sft_adapter_path": "adapters/sft",
    "data_dir": "data/dpo",
    "num_layers": 8,
    "lora_parameters": {"rank": 8, "dropout": 0.05, "scale": 20.0},
    "batch_size": 4,
    "iters": 200,
    "learning_rate": 5e-5,
    "beta": 0.1,
    "adapter_path": "adapters/dpo",
}


def test_valid_config_passes():
    validate_dpo_config(deepcopy(VALID_CFG))


def test_missing_key_rejected():
    cfg = deepcopy(VALID_CFG)
    del cfg["beta"]
    with pytest.raises(ValueError, match="missing required keys"):
        validate_dpo_config(cfg)


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_layers", 0),
        ("num_layers", -1),
        ("batch_size", 0),
        ("iters", 0),
        ("learning_rate", 0),
        ("learning_rate", -1e-5),
        ("beta", 0),
        ("beta", -0.1),
    ],
)
def test_non_positive_numeric_fields_rejected(field, value):
    cfg = deepcopy(VALID_CFG)
    cfg[field] = value
    with pytest.raises(ValueError):
        validate_dpo_config(cfg)


@pytest.mark.parametrize(
    "lora_overrides",
    [
        {"rank": 0},
        {"rank": -8},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"scale": 0},
    ],
)
def test_bad_lora_parameters_rejected(lora_overrides):
    cfg = deepcopy(VALID_CFG)
    cfg["lora_parameters"] = {**cfg["lora_parameters"], **lora_overrides}
    with pytest.raises(ValueError):
        validate_dpo_config(cfg)


def test_not_a_mapping_rejected():
    with pytest.raises(ValueError, match="mapping"):
        validate_dpo_config(["not", "a", "dict"])


def test_load_dpo_config_reads_yaml_and_validates(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(VALID_CFG))
    cfg = load_dpo_config(path)
    assert cfg["beta"] == pytest.approx(0.1)


def test_load_dpo_config_reads_the_real_repo_config():
    repo_config = Path(__file__).resolve().parents[2] / "configs" / "dpo_config.yaml"
    cfg = load_dpo_config(repo_config)
    assert cfg["iters"] > 0
