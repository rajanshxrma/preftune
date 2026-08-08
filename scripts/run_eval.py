#!/usr/bin/env python3
"""Build results/report.json: SFT-only vs. SFT+DPO on held-out data.

Loads two checkpoints:
  - "sft_only":  models/sft_fused  (no adapter on top)
  - "sft_dpo":   models/sft_fused  + adapters/dpo

and evaluates both on data/dpo/test.jsonl (40 pairs, never used in
training or hyperparameter selection for either stage). Also runs a small
beta ablation if `--ablation-betas` is given, training short additional
DPO runs at different beta values and comparing reward accuracy -- see
README "Results" / "How It Works" for what this checks.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlx_lm import load

from preftune.data import load_jsonl
from preftune.eval import directness_eval, preference_accuracy
from preftune.json_utils import sanitize_for_json
from preftune.lora_config import load_dpo_config


def load_checkpoint(base_model: str, adapter_path: str | None):
    if adapter_path:
        model, tokenizer = load(base_model, adapter_path=adapter_path)
    else:
        model, tokenizer = load(base_model)
    return model, tokenizer


def run_beta_ablation(
    dpo_config_path: Path, betas: list[float], n_iters: int
) -> list[dict]:
    """Short DPO training runs at different beta values, same data/steps.

    This is deliberately *short* (n_iters, far fewer than the full DPO
    run) -- it exists to check beta sensitivity, not to produce a
    deployable checkpoint, so the results are directional, not exhaustive.

    Each beta value is trained and evaluated in its own subprocess
    (scripts/run_beta_ablation_leg.py) rather than in a loop in this
    process. An in-process version of this loop reliably hung partway
    through (MLX/Metal memory from the previous leg's models wasn't fully
    released between iterations, and usage climbed until the machine
    started swap-thrashing) -- see that script's docstring and README
    Limitations for the real run that hit this.
    """
    results = []
    for beta in betas:
        print(f"\n=== beta ablation: beta={beta} (subprocess) ===", flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent / "run_beta_ablation_leg.py"),
                "--dpo-config",
                str(dpo_config_path),
                "--beta",
                str(beta),
                "--iters",
                str(n_iters),
            ],
            capture_output=True,
            text=True,
        )
        print(proc.stdout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError(f"beta={beta} ablation leg failed (exit {proc.returncode})")

        result_line = next(
            line for line in proc.stdout.splitlines() if line.startswith("PREFTUNE_ABLATION_RESULT=")
        )
        result = json.loads(result_line[len("PREFTUNE_ABLATION_RESULT=") :])
        results.append(result)
        print(f"beta={beta} -> held-out test accuracy={result['held_out_test_accuracy']:.3f}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpo-config", type=Path, default=Path("configs/dpo_config.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/report.json"))
    parser.add_argument(
        "--ablation-betas",
        type=float,
        nargs="*",
        default=[0.01, 0.1, 0.5],
        help="beta values to sweep for the ablation (short runs)",
    )
    parser.add_argument("--ablation-iters", type=int, default=40)
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument(
        "--eval-prompts-n",
        type=int,
        default=15,
        help="number of held-out test prompts to actually generate from for the directness check",
    )
    cli_args = parser.parse_args()

    cfg = load_dpo_config(cli_args.dpo_config)
    test_pairs = load_jsonl(Path(cfg["data_dir"]) / "test.jsonl")
    print(f"held-out test pairs: {len(test_pairs)}")

    t0 = time.time()
    report: dict = {
        "generated_at_unix": time.time(),
        "base_model": cfg["base_model"],
        "held_out_test_set": str(Path(cfg["data_dir"]) / "test.jsonl"),
        "n_test_pairs": len(test_pairs),
    }

    print("\n=== evaluating SFT-only checkpoint ===")
    sft_model, tokenizer = load_checkpoint(cfg["base_model"], adapter_path=None)
    sft_pref = preference_accuracy(sft_model, tokenizer, test_pairs)
    sft_directness = directness_eval(
        sft_model, tokenizer, [p["prompt"] for p in test_pairs[: cli_args.eval_prompts_n]]
    )
    report["sft_only"] = {
        "preference_accuracy": sft_pref.accuracy,
        "mean_logp_margin": sft_pref.mean_margin,
        "mean_directness": sft_directness["mean_directness"],
        "sample_completions": sft_directness["completions"][:5],
    }
    print(f"SFT-only preference accuracy: {sft_pref.accuracy:.3f}")
    del sft_model

    print("\n=== evaluating SFT+DPO checkpoint ===")
    dpo_model, tokenizer = load_checkpoint(cfg["base_model"], adapter_path=cfg["adapter_path"])
    dpo_pref = preference_accuracy(dpo_model, tokenizer, test_pairs)
    dpo_directness = directness_eval(
        dpo_model, tokenizer, [p["prompt"] for p in test_pairs[: cli_args.eval_prompts_n]]
    )
    report["sft_dpo"] = {
        "preference_accuracy": dpo_pref.accuracy,
        "mean_logp_margin": dpo_pref.mean_margin,
        "mean_directness": dpo_directness["mean_directness"],
        "sample_completions": dpo_directness["completions"][:5],
    }
    print(f"SFT+DPO preference accuracy: {dpo_pref.accuracy:.3f}")
    del dpo_model

    report["delta"] = {
        "preference_accuracy": dpo_pref.accuracy - sft_pref.accuracy,
        "mean_logp_margin": dpo_pref.mean_margin - sft_pref.mean_margin,
        "mean_directness": dpo_directness["mean_directness"] - sft_directness["mean_directness"],
    }

    if not cli_args.skip_ablation:
        report["beta_ablation"] = run_beta_ablation(
            cli_args.dpo_config, cli_args.ablation_betas, cli_args.ablation_iters
        )

    report["wall_clock_seconds"] = time.time() - t0

    cli_args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(cli_args.out, "w") as f:
        json.dump(sanitize_for_json(report), f, indent=2, sort_keys=True)
    print(f"\nwrote {cli_args.out}")


if __name__ == "__main__":
    main()
