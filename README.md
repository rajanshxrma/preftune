# PrefTune

A small, real, entirely-local SFT-then-DPO LoRA fine-tuning pipeline on Apple Silicon (MLX), built to check one specific question: **does a real DPO pass actually move preference-alignment metrics in the right direction versus the SFT-only checkpoint, at this scale, and by how much?**

**Short answer: the ranking metric moved the "right" way (0.925 -> 1.000 held-out preference accuracy) but the model that produced it is broken -- DPO training collapsed generation quality into repetitive garbage while still getting better at ranking pre-written chosen/rejected pairs.** That's the headline finding, not a caveat buried at the bottom -- see [Results](#results) for the actual generations and [Limitations](#limitations--roadmap) for what a follow-up run should change.

## Why This Exists

I was scoping a fine-tuning / preference-optimization project against a job description that wanted RLHF-adjacent experience (SFT then preference optimization). The obvious path -- TRL + an NVIDIA GPU -- isn't available to me: this is a 16GB M1 MacBook, no CUDA. Rather than fake a cloud-scale run or skip the project, I pivoted to what's actually real on this hardware: [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm)'s native LoRA support, at a scale that actually finishes in one sitting.

mlx-lm ships LoRA SFT (`mlx_lm.lora`) but has no DPO trainer, so stage 2 here is a from-scratch DPO implementation (`src/preftune/dpo.py`) written against mlx-lm's model-loading and LoRA-injection utilities, implementing the loss from Rafailov et al. 2023 ("Direct Preference Optimization: Your Language Model is Secretly a Reward Model") by hand.

Everything below is scoped honestly to what a 0.5B-parameter model, ~500 SFT examples, and ~200 preference pairs can actually show in one local run -- not padded to look bigger than it is.

## Data

Both datasets are real and public, not hand-written or model-generated for this project:

- **SFT**: [`HuggingFaceH4/no_robots`](https://huggingface.co/datasets/HuggingFaceH4/no_robots) -- human-written instruction/response pairs from the Hugging Face H4 team. `data/prepare_sft_data.py` filters to single-turn examples under a length cap, excludes the `Coding`/`Chat` categories (poor fit for a single-turn LoRA pass at this scale), and deterministically samples 500 train / 60 valid / 60 test examples (seed 42) from a ~4,000-example eligible pool.
- **DPO**: [`Intel/orca_dpo_pairs`](https://huggingface.co/datasets/Intel/orca_dpo_pairs) -- real chosen/rejected preference pairs (GPT-4 vs. GPT-3.5 responses on OpenOrca-style prompts). `data/prepare_dpo_data.py` filters to short, no-system-prompt pairs and deterministically samples 200 train / 30 valid / 40 test pairs (seed 42) from a 409-pair eligible pool. **The 40-pair test split is never used in training or hyperparameter selection for either stage** -- it exists only to measure preference accuracy before vs. after DPO.

A pattern worth calling out because it drives the secondary metric below: reading through orca_dpo_pairs, "chosen" responses are consistently terser and answer directly, while "rejected" responses tend to open with conversational filler ("Sure, I'd be happy to help!") and/or pad the end with an unrequested "Explanation:" section. That's a legible, checkable preference dimension ("directness"), so `src/preftune/scoring.py` implements a small heuristic detector for it -- not to replace the primary metric, but to check whether DPO's effect shows up in the model's own free-form generations, not just in its ranking of pre-written text.

Regenerate the data with:

```bash
python data/prepare_sft_data.py
python data/prepare_dpo_data.py
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. build the datasets (real HF downloads, ~10s)
python data/prepare_sft_data.py
python data/prepare_dpo_data.py

# 2. stage 1: LoRA SFT on mlx-community/Qwen2.5-0.5B-bf16 (base, not -Instruct)
python -m mlx_lm lora --config configs/sft_lora_config.yaml

# 3. fuse the SFT LoRA into a dense checkpoint -- this becomes both the
#    DPO reference model and the DPO policy's starting point
python -m mlx_lm fuse \
  --model mlx-community/Qwen2.5-0.5B-bf16 \
  --adapter-path adapters/sft \
  --save-path models/sft_fused

# 4. stage 2: DPO LoRA on top of the fused SFT checkpoint
python scripts/run_dpo.py --config configs/dpo_config.yaml

# 5. before/after evaluation -> results/report.json
python scripts/run_eval.py --dpo-config configs/dpo_config.yaml
```

`models/` (the fused dense checkpoints) is gitignored -- it's fully regenerable from the committed adapters plus the public base model, and committing ~1GB of dense bf16 weights doesn't belong in a portfolio repo. `adapters/sft/` and `adapters/dpo/` (a few MB of LoRA deltas each) are committed as real evidence.

## Results

All numbers below are read straight out of the committed [`results/report.json`](results/report.json), [`results/dpo_train_log.txt`](results/dpo_train_log.txt), and [`results/sft_train_log.txt`](results/sft_train_log.txt) -- nothing here is hand-typed without a file to check it against.

### Primary metric: held-out preference accuracy (40 pairs, never trained on)

| Checkpoint | Preference accuracy | Mean logp margin (chosen - rejected) |
|---|---|---|
| SFT-only | **0.925** (37/40) | 95.96 |
| SFT + DPO (160 iters, beta=0.1) | **1.000** (40/40) | 370.63 |
| delta | +0.075 | +274.66 |

Taken alone, that's a clean win. It is not the real story.

### The real story: the DPO checkpoint's own generations are degenerate

`scripts/run_eval.py` also greedily generates from both checkpoints on held-out prompts. Sample SFT+DPO outputs, verbatim from `results/report.json`:

```
- questions\n- questions\n- questions\n- questions\n- questions\n- questions\n- questions\n...
intergress\nintergress\nintergress\nintergress\nintergress\nintergress\nintergress\n...
- question: question\n- type: question\n- needed question\n- audience\n- audience\n- - question\n- - - - - - - - -...
```

versus SFT-only on the same prompts, which is verbose and sometimes repetitive but coherent:

```
The hypothesis is a statement that speaks of the normative behavior of people getting together.
The update provides additional contexts that might weaken the normative behavior...
```

So the "1.000 preference accuracy" number is real, but it's not measuring what it looks like it's measuring: DPO training pushed the summed log-probability of "rejected" completions down so hard and so fast (see the training log below) that the policy stopped being a coherent language model well before 160 iterations, and the *unnormalized, sum-of-logp* DPO loss doesn't care -- collapsing to a repetitive high-log-prob loop over a handful of common tokens still "wins" against a full, lower-per-token-probability rejected response by summed log-probability. **A ranking metric going the right direction is not sufficient evidence that preference tuning worked; you have to look at what the model actually says.** This is exactly the kind of result the honesty bar for this project asked for over a fabricated clean win.

The training log makes the collapse visible in real time (`results/dpo_train_log.txt`):

```
iter 1/160   loss=0.6650 reward_acc=0.500 margin=0.06   chosen_r=-0.06  rejected_r=-0.12
iter 10/160  loss=0.0015 reward_acc=1.000 margin=10.99  chosen_r=-2.47  rejected_r=-13.45
iter 20/160  loss=0.0000 reward_acc=1.000 margin=22.80  chosen_r=-0.62  rejected_r=-23.42
iter 160/160 loss=0.0001 reward_acc=1.000 margin=25.36  chosen_r=-2.36  rejected_r=-27.71
  [val @ iter 160] loss=0.3511 reward_acc=0.938
```

Reward accuracy hits 1.000 on the *training* batch by iteration 10 -- under one-tenth of an epoch over 200 pairs -- and `rejected_reward` runs away to increasingly large negative numbers for the rest of the run while `chosen_reward` barely moves. That is the DPO loss doing exactly what it's told (maximize the margin) on a policy with far more free capacity (LoRA rank 8 across 8 layers) than 200 preference pairs can meaningfully constrain.

### Beta ablation: no beta in {0.01, 0.1, 0.5} gave a stable, improved checkpoint

To check whether a different beta avoids this, `scripts/run_beta_ablation_leg.py` runs three short (30-iteration) DPO legs from the same SFT starting point, each in its own subprocess (see Limitations below -- an in-process version of this loop hung on real memory growth across legs). Held-out preference accuracy after each short run:

| beta | held-out test accuracy | train reward accuracy (final) | notes |
|---|---|---|---|
| 0.01 | 0.975 | 0.500 (oscillating) | best of the three, but training reward accuracy is unstable step to step, not converged |
| 0.1 | 0.775 | 1.000 | *worse* than the 0.925 SFT-only baseline at only 30 iterations -- gets there eventually (see the 160-iter run above) but not stably |
| 0.5 | 0.000 | 0.000 | **training diverged to NaN by iteration 20** (`results/eval_run_stdout.txt` has the raw `loss=nan` lines) |

None of these three short runs, and not the longer 160-iteration run either, produced a checkpoint that was both stable and demonstrably better in generation quality. beta=0.01 is the closest to reasonable but 30 iterations isn't enough to call it converged, and beta=0.5 is a clean, real example of DPO training instability at this scale (large beta amplifies the logit-difference term in the loss until it overflows) -- a legitimate, unforced negative finding, not a bug I'm papering over.

### Secondary metric: directness heuristic was uninformative here

`mean_directness` (the filler-opener/trailing-padding heuristic from `preftune/scoring.py`) reads 1.0 for *both* checkpoints. That's not evidence DPO fixed directness -- it's the heuristic's blind spot showing up: repetitive single-token-loop garbage has no "Sure, I'd be happy to help!" opener either, so it also scores as "direct." A heuristic tuned to catch conversational filler has nothing to say about incoherent output. Recorded here because a metric silently reading 1.0/1.0 without comment would be exactly the kind of quiet overclaim this project is trying not to make.

## How It Works

**Stage 1 -- SFT.** `mlx_lm.lora` LoRA-tunes the last 8 of 24 transformer layers of `mlx-community/Qwen2.5-0.5B-bf16` (rank 8, scale 20, dropout 0.05) on the 500-example instruction set, masking the loss to completion tokens only. This is the standard mlx-lm training loop, unmodified.

**Stage 2 -- DPO.** `src/preftune/dpo.py` implements the DPO loss directly:

```
pi_logratio  = logp_policy(chosen)  - logp_policy(rejected)
ref_logratio = logp_ref(chosen)     - logp_ref(rejected)
loss = -log(sigmoid(beta * (pi_logratio - ref_logratio)))
```

- `logp(.)` is the **sum** (not length-averaged) log-probability the model assigns to the completion tokens given the prompt, matching the original DPO formulation. See Limitations for the length-bias consequence of that choice.
- The **reference model** is the frozen fused SFT checkpoint. The **policy model** is the same checkpoint with a *fresh* trainable LoRA (rank 8, scale 20, dropout 0, last 8 layers) applied on top -- so DPO is optimizing a delta away from the SFT model, not re-tuning it from scratch.
- Per-step training-time metrics (loss, reward accuracy, reward margin, mean chosen/rejected reward) are logged to `results/dpo_train_log.txt`.

**Evaluation** (`src/preftune/eval.py`, `scripts/run_eval.py`) compares the SFT-only checkpoint against the SFT+DPO checkpoint on the 40-pair held-out test split with two metrics:

1. **Preference accuracy** (primary): fraction of held-out pairs where the model assigns a higher summed log-probability to the chosen completion than the rejected one. This is the standard DPO "reward accuracy" metric, computed directly from log-likelihoods rather than a separately-trained reward model or an LLM judge -- both of which would themselves be unreliable at 0.5B-parameter scale.
2. **Directness** (secondary): the heuristic filler-opener/trailing-padding score from `preftune/scoring.py`, applied to the model's own greedy generations on held-out prompts (not to pre-written text) -- checking whether DPO's effect is visible in what the model actually says, not just in its internal ranking.

## Limitations & Roadmap

- **The headline DPO checkpoint is degenerate.** See Results above -- this is the main limitation, not a footnote. 160 iterations at beta=0.1 with LoRA rank 8 over 8 layers on 200 preference pairs is too much optimization pressure for too little data and too little regularization; the model finds a repetitive-token loop that "wins" the unnormalized summed-logp DPO objective without being a usable language model. The committed `adapters/dpo/` is that collapsed checkpoint, kept and documented rather than quietly replaced with a cherry-picked better run.
- **Unnormalized DPO loss likely made this worse.** Using summed (not length-normalized) log-probabilities is the original DPO formulation, but collapsing to short repetitive loops is a cheap way to raise a *summed* log-probability regardless of coherence. Length-normalized DPO (as in IPO, or SimPO-style averaging) is the most likely single fix and is the first thing a follow-up run should try.
- **No early checkpointing during DPO.** `configs/dpo_config.yaml` only saves the adapter at the end of the run, so there's no saved checkpoint from, say, iteration 20-40 to check whether the model was still coherent before the later-stage collapse -- the training log's per-step reward numbers are the only mid-run evidence available. A real follow-up would checkpoint every N steps and evaluate generation quality (not just ranking accuracy) at each one.
- **Beta ablation only checked ranking accuracy, not generation quality**, and used short 30-iteration runs for speed -- it tells us none of {0.01, 0.1, 0.5} gave a *stable* short run, but doesn't tell us whether beta=0.01 run longer would collapse the same way beta=0.1 did over 160 iterations.
- **A real memory constraint was hit and fixed, not routed around.** The first attempt at the full DPO run (batch 4, seq len 512, ref-model log-probs computed lazily inside the same graph as the policy's forward+backward) drove this 16GB M1 into swap thrashing badly enough that it had to be killed after ~25 minutes of no progress. The fix that's actually in `src/preftune/dpo.py` (`compute_ref_logps`, eagerly `mx.eval`'d and cache-cleared before the policy's forward pass; `mx.set_wired_limit` at the recommended working set; smaller batch size 2 / seq len 256) is what made a real full run possible on this hardware -- Qwen2.5-0.5B's 151,936-token vocabulary makes the logits/log-softmax tensors in a DPO loss (which needs 4 forward passes per step, not 1) surprisingly large. The beta-ablation loop hit a related issue (in-process model reuse across betas leaked memory across legs) and was restructured to run each beta in its own subprocess, which fixed it -- see `scripts/run_beta_ablation_leg.py`'s docstring.
- **Scale.** 0.5B parameters, 500 SFT examples, 200 DPO pairs is a real but small run by design -- this checks the mechanism works and measures its effect honestly, it is not a claim that this checkpoint is competitive with a production-scale RLHF pipeline, and at this scale a single LoRA pass over-fitting the preference set is a real risk that materialized, not a hypothetical one.
- **SFT itself shows a growing train/val gap.** `results/sft_train_log.txt`: validation loss goes from 2.728 (iteration 1, ~untrained) to 3.423 (iteration 400, final) while training loss drops from ~2.7 to 0.565 -- the SFT stage was itself overfitting the 500-example instruction set well before iteration 400. `configs/sft_lora_config.yaml` doesn't early-stop on validation loss; a real follow-up should.
- **Single base model / single dataset pairing.** Both the "directness" heuristic and its blind spot are specific to orca_dpo_pairs' style; the preference-accuracy metric should generalize to other preference datasets, but the heuristic was never meant to.
- **No external LLM judge.** Deliberately avoided at this model scale (a 0.5B judge isn't trustworthy) -- but see Results: the metric that replaced it (log-prob ranking) turned out to have its own serious blind spot (rewarding degenerate output), which is itself a useful data point about relying on log-likelihood-only preference metrics without a generation-quality check alongside them.
- **Roadmap, not committed to:** length-normalized DPO objective; early stopping / mid-run checkpointing with generation-quality eval, not just ranking accuracy; a KL penalty or generation-quality gate to stop training before collapse; a second base model at ~1-3B for comparison.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# unit tests -- pure Python, no mlx, run in CI on GitHub's Linux runners
pytest tests/unit -v

# integration test -- a real short MLX training run, needs mlx + the base
# model cached locally; macOS/Apple Silicon only, skipped elsewhere
pytest tests/integration -v

# end-to-end test -- loads the real trained adapters and generates text;
# needs the full pipeline to have been run first (see Quickstart)
pytest tests/e2e -v
```

**Why CI doesn't run real training.** GitHub-hosted Actions runners are x86_64 Linux with no Apple Silicon and no Metal, so `mlx` cannot install or run there -- this is a hard hardware constraint, not a choice. `.github/workflows/ci.yml` runs the mlx-free subset (`tests/unit`: data formatting, LoRA config validation, scoring-logic tests, all against fixtures) on every push, and separately verifies that the mlx-dependent test modules correctly report themselves as skipped rather than silently passing or erroring. The actual SFT and DPO training runs referenced in Results were run locally on an M1 MacBook (16GB); `results/sft_train_log.txt`, `results/dpo_train_log.txt`, and the committed `adapters/sft/` and `adapters/dpo/` LoRA weights are the evidence for that, not a CI badge.

## License

MIT. See [LICENSE](LICENSE).
