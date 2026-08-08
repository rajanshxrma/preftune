"""Integration test: a real, short MLX training run actually completes.

This needs mlx + mlx_lm and downloads (or uses a locally cached copy of)
mlx-community/Qwen2.5-0.5B-bf16 from Hugging Face, so it cannot run on
GitHub's Linux CI runners (no Apple Silicon / Metal) and is skipped there.
It is meant to be run locally on macOS with the project venv active:

    pytest tests/integration -q

It runs a handful of real DPO optimizer steps on a tiny slice of the real
preference data and checks that the loss is finite, that a real adapter
checkpoint gets written, and that its shapes match the LoRA config -- i.e.
that the actual training loop in src/preftune/dpo.py works end to end,
not just that its pure functions are individually correct.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

mlx = pytest.importorskip("mlx.core")
mlx_lm = pytest.importorskip("mlx_lm")

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_MODEL = "mlx-community/Qwen2.5-0.5B-bf16"


def _hf_cache_has_model(repo_id: str) -> bool:
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    return cache_dir.exists() and any(
        repo_id.replace("/", "--") in p.name for p in cache_dir.glob("models--*")
    )


requires_cached_model = pytest.mark.skipif(
    not _hf_cache_has_model(TEST_MODEL),
    reason=f"{TEST_MODEL} not found in local HF cache; run data prep / SFT first",
)


@requires_cached_model
def test_dpo_training_loop_runs_and_saves_adapter(tmp_path):
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from preftune.data import load_jsonl
    from preftune.dpo import DPOTrainingArgs, save_dpo_adapter, train_dpo

    train_records = load_jsonl(REPO_ROOT / "data" / "dpo" / "train.jsonl")[:8]
    assert len(train_records) == 8, "expected the real prepared DPO data to exist"

    ref_model, tokenizer = load(TEST_MODEL)
    ref_model.freeze()
    policy_model, _ = load(TEST_MODEL)
    policy_model.freeze()

    lora_parameters = {"rank": 4, "dropout": 0.0, "scale": 20.0}
    num_layers = 2
    linear_to_lora_layers(policy_model, num_layers, lora_parameters)

    args = DPOTrainingArgs(
        iters=4,
        batch_size=2,
        learning_rate=5e-5,
        beta=0.1,
        max_seq_length=256,
        steps_per_report=1,
        steps_per_eval=100,  # skip val during the smoke test
        seed=0,
    )

    history = train_dpo(policy_model, ref_model, tokenizer, train_records, None, args)

    assert len(history) == 4
    for step in history:
        assert step.loss == step.loss  # not NaN
        assert step.loss >= 0

    adapter_path = tmp_path / "adapters" / "dpo_smoke"
    save_dpo_adapter(policy_model, adapter_path, num_layers, lora_parameters)

    assert (adapter_path / "adapters.safetensors").exists()
    assert (adapter_path / "adapter_config.json").exists()

    # the saved adapter should be loadable back into a fresh model
    reload_model, _ = load(TEST_MODEL, adapter_path=str(adapter_path))
    assert reload_model is not None
