# PrefTune

PrefTune fits an instruction adapter and then a preference adapter for Qwen2.5-0.5B
using MLX on Apple Silicon. At 160 DPO iterations, chosen completions outranked
rejected ones on 40 of 40 held-out pairs, up from 37 of 40 after supervised
fine-tuning (SFT). Greedy generations from the final DPO checkpoint repeatedly loop
over the same words.

## Compare the ranking and generation results

| Checkpoint | Held-out preference accuracy | Mean chosen − rejected log-probability |
|---|---:|---:|
| SFT | 37/40 (92.5%) | 95.96 |
| SFT + DPO, β = 0.1 | 40/40 (100%) | 370.63 |

The [evaluation script](scripts/run_eval.py) scores the two supplied completions for
each preference pair, then generates new answers from both checkpoints using the same
held-out prompts. The first saved completion starts with “The hypothesis is a
statement that speaks of the normative behavior of people getting together” under SFT
and repeats “- questions” under SFT + DPO. You can inspect both completions and the
other samples in the [evaluation report](results/report.json).

The [DPO log](results/dpo_train_log.txt) shows what drove the training margin. By step
10, reward accuracy was already 1.0 on that training batch. At step 160 the mean
chosen reward was −2.36 and the rejected reward was −27.71. The ranking metric only
checks the relative scores of the supplied completions. The
[directness heuristic](src/preftune/scoring.py) also scored both checkpoints 1.0
because its opener and padding checks miss repetition.

### Short-run controls

Each 30-step run starts from the same fused SFT model and a fresh adapter. The SFT
baseline is 92.5% on the same 40 test pairs.

| β | Held-out preference accuracy | Final batch reward accuracy |
|---|---:|---:|
| 0.01 | 97.5% | 50% |
| 0.1 | 77.5% | 100% |
| 0.5 | 0% | 0% |

At β = 0.5 the [ablation log](results/eval_run_stdout.txt) records NaN loss by step
20, so the reported zero follows numerical divergence. The ablation only scores pairs.
It leaves generation quality at other β values and the onset of collapse in the
160-step run unresolved.

## From instruction data to a preference adapter

1. [SFT preparation](data/prepare_sft_data.py) filters and samples 500 training, 60
   validation and 60 test examples from the human-written
   [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots).
   [The SFT config](configs/sft_lora_config.yaml) adapts the last eight layers of
   [Qwen2.5-0.5B-bf16](https://huggingface.co/mlx-community/Qwen2.5-0.5B-bf16) with
   rank-8 LoRA and masks the prompt out of the loss. The
   [training log](results/sft_train_log.txt) shows validation loss growing from 2.728
   to 3.423 over 400 iterations.
2. [Preference preparation](data/prepare_dpo_data.py) takes 200 training, 30
   validation and 40 test pairs from
   [Intel/orca_dpo_pairs](https://huggingface.co/datasets/Intel/orca_dpo_pairs). The
   trainer uses a frozen copy of the fused SFT model as the reference and adds a fresh
   rank-8 policy adapter. Both preparation scripts use seed 42.
3. [The DPO implementation](src/preftune/dpo.py) applies the
   [Rafailov et al. objective](https://arxiv.org/abs/2305.18290). It sums the
   completion token log-probabilities, computes the chosen-minus-rejected margin for
   each model, and minimizes `-log(sigmoid(β × (policy_margin − reference_margin)))`.

The reference passes run before the policy's forward and backward passes. The trainer
evaluates the reference scores eagerly and clears the MLX cache before proceeding.
That change and the [configured](configs/dpo_config.yaml) batch size of 2 and sequence
cap of 256 fit the recorded 16 GB M1 run after the initial batch size of 4 and cap of
512 exhausted memory. The beta sweep starts
[a fresh process for each run](scripts/run_beta_ablation_leg.py).

## Evaluate the saved adapters or rebuild them

Use an Apple Silicon Mac. The repository contains the prepared splits and
[SFT](adapters/sft) and [DPO](adapters/dpo) adapters. To fuse the base model with the
saved SFT adapter and reproduce the comparison, run from the checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m mlx_lm fuse \
  --model mlx-community/Qwen2.5-0.5B-bf16 \
  --adapter-path adapters/sft \
  --save-path models/sft_fused

python scripts/run_eval.py --dpo-config configs/dpo_config.yaml \
  --ablation-iters 30 --out results/local-report.json
```

The fused weights are generated locally. Add `--skip-ablation` to evaluate just the
two saved checkpoints. For a full retrain, run these commands in order, placing the
fuse command between SFT and DPO.

```bash
python data/prepare_sft_data.py
python data/prepare_dpo_data.py
python -m mlx_lm lora --config configs/sft_lora_config.yaml
# Run the fuse command above before training the DPO adapter.
python scripts/run_dpo.py --config configs/dpo_config.yaml
```

Training overwrites the adapter output files. To compare the new checkpoints, rerun
the evaluation command.

## Test coverage

```bash
python -m pytest tests/unit -v
python -m pytest tests/integration tests/e2e -v -rs
```

[Linux CI](.github/workflows/ci.yml) installs `requirements-ci.txt`, runs the
MLX-free unit tests and checks that the MLX-dependent suites report skips. On Apple
Silicon, the [training smoke test](tests/integration/test_training_smoke.py) uses a
locally cached base model and the
[generation test](tests/e2e/test_generate_compare.py) uses the fused model and DPO
adapter. The latter checks for nonempty, different outputs.

If you found this useful, consider starring the repo. It helps other people find it.

[MIT license](LICENSE)
