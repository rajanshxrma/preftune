"""End-to-end test: load the real trained adapters and generate real text.

Requires the full pipeline to have actually been run locally (mlx_lm.lora
for SFT, mlx_lm.fuse to produce models/sft_fused, and scripts/run_dpo.py
for the DPO adapter) -- skipped if those artifacts aren't present, and
always skipped on GitHub CI (no mlx). This is the "does the shipped
checkpoint actually work" check: it loads the SFT-only and SFT+DPO
checkpoints and confirms both produce real, non-empty, non-identical
generations on a held-out prompt.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

REPO_ROOT = Path(__file__).resolve().parents[2]
SFT_FUSED = REPO_ROOT / "models" / "sft_fused"
DPO_ADAPTER = REPO_ROOT / "adapters" / "dpo"

requires_trained_checkpoints = pytest.mark.skipif(
    not (SFT_FUSED.exists() and DPO_ADAPTER.exists()),
    reason="trained checkpoints not present locally; run the full pipeline first "
    "(see README Quickstart)",
)


@requires_trained_checkpoints
def test_sft_and_dpo_checkpoints_generate_real_and_different_text():
    from mlx_lm import load

    from preftune.eval import generate_completions

    held_out_prompt = "What is the capital of France?"

    sft_model, tokenizer = load(str(SFT_FUSED))
    sft_out = generate_completions(sft_model, tokenizer, [held_out_prompt], max_tokens=40)[0]
    del sft_model

    dpo_model, tokenizer = load(str(SFT_FUSED), adapter_path=str(DPO_ADAPTER))
    dpo_out = generate_completions(dpo_model, tokenizer, [held_out_prompt], max_tokens=40)[0]
    del dpo_model

    assert isinstance(sft_out, str) and len(sft_out.strip()) > 0
    assert isinstance(dpo_out, str) and len(dpo_out.strip()) > 0
    # DPO adapter should have actually changed the trainable weights, so
    # greedy generation on the same prompt should not be byte-identical.
    assert sft_out != dpo_out
