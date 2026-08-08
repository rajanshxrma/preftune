"""Stage 2: DPO (Direct Preference Optimization) LoRA training.

mlx_lm ships LoRA SFT (`mlx_lm.lora`) but has no DPO trainer, so this is a
from-scratch implementation of the DPO loss from Rafailov et al. 2023
("Direct Preference Optimization: Your Language Model is Secretly a
Reward Model"), built on mlx_lm's model-loading and LoRA-injection
utilities so the two stages share a base model, tokenizer, and adapter
format.

Policy model: the fused SFT checkpoint (base + stage-1 LoRA merged), with
a *fresh* trainable LoRA applied on top.
Reference model: the same fused SFT checkpoint, frozen (no LoRA, no
gradient) -- this is what the DPO loss measures the policy's shift
against.

DPO loss for one (prompt, chosen, rejected) triple:

    pi_logratio  = logp_policy(chosen)  - logp_policy(rejected)
    ref_logratio = logp_ref(chosen)     - logp_ref(rejected)
    loss = -log(sigmoid(beta * (pi_logratio - ref_logratio)))

where logp(.) is the *sum* (not length-averaged) log probability the
model assigns to the completion tokens given the prompt -- this is the
standard, unnormalized DPO objective. See README "Limitations" for the
length-bias consequence of that choice.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from .data import load_jsonl, tokenize_pair, validate_dpo_record


@dataclass
class DPOTrainingArgs:
    iters: int = 200
    batch_size: int = 4
    learning_rate: float = 5e-5
    beta: float = 0.1
    max_seq_length: int = 512
    steps_per_report: int = 10
    steps_per_eval: int = 50
    val_batches: int = 8
    seed: int = 42


@dataclass
class DPOStepMetrics:
    iteration: int
    loss: float
    reward_accuracy: float
    reward_margin: float
    chosen_reward: float
    rejected_reward: float


def pad_batch(seqs: list[list[int]]) -> tuple[mx.array, mx.array]:
    """Right-pad a list of variable-length token id lists into a matrix."""
    max_len = max(len(s) for s in seqs)
    arr = np.zeros((len(seqs), max_len), dtype=np.int32)
    for i, s in enumerate(seqs):
        arr[i, : len(s)] = s
    return mx.array(arr), mx.array([len(s) for s in seqs])


def build_padded_pair_batch(
    tokenizer, records: list[dict], max_len: int
) -> dict[str, mx.array]:
    """Tokenize+pad a batch of preference records into model-ready arrays."""
    chosen_seqs, chosen_plens = [], []
    rejected_seqs, rejected_plens = [], []
    for r in records:
        ids_c, plen_c = tokenize_pair(tokenizer, r["prompt"], r["chosen"], max_len)
        ids_r, plen_r = tokenize_pair(tokenizer, r["prompt"], r["rejected"], max_len)
        chosen_seqs.append(ids_c)
        chosen_plens.append(plen_c)
        rejected_seqs.append(ids_r)
        rejected_plens.append(plen_r)

    chosen_ids, chosen_lens = pad_batch(chosen_seqs)
    rejected_ids, rejected_lens = pad_batch(rejected_seqs)
    return {
        "chosen_ids": chosen_ids,
        "chosen_prompt_lens": mx.array(chosen_plens),
        "chosen_seq_lens": chosen_lens,
        "rejected_ids": rejected_ids,
        "rejected_prompt_lens": mx.array(rejected_plens),
        "rejected_seq_lens": rejected_lens,
    }


def sequence_logps(model, ids: mx.array, prompt_lens: mx.array, seq_lens: mx.array) -> mx.array:
    """Sum log p(token | prefix) over the completion region of each sequence.

    `ids` is (B, T). Completion region for row b is positions
    [prompt_lens[b], seq_lens[b]) in the *original* (unshifted) sequence.
    """
    inputs = ids[:, :-1]
    targets = ids[:, 1:]
    logits = model(inputs).astype(mx.float32)
    logprobs = nn.log_softmax(logits, axis=-1)
    token_logp = mx.take_along_axis(logprobs, targets[..., None], axis=-1)[..., 0]

    # targets[:, i] corresponds to original position i+1
    steps = mx.arange(1, ids.shape[1])
    mask = (steps[None, :] >= prompt_lens[:, None]) & (
        steps[None, :] < seq_lens[:, None]
    )
    return (token_logp * mask).sum(axis=-1)


def compute_ref_logps(ref_model, batch: dict[str, mx.array]) -> tuple[mx.array, mx.array]:
    """Compute and *eagerly evaluate* the frozen reference model's summed
    completion log-probs for a batch.

    Doing this as its own step (rather than inline inside the policy's
    loss/grad closure) matters a lot at this vocab size (151,936): mlx is
    lazy, so without an explicit `mx.eval` here the reference model's
    full-vocab logits/log-softmax intermediates stay un-materialized and
    get bundled into the same deferred graph as the policy's forward +
    backward pass, roughly doubling peak memory during the single
    `mx.eval` that would otherwise resolve everything at once. Evaluating
    the (gradient-free) reference values first and freeing their
    intermediates before the policy's forward pass starts is what makes
    DPO training at this vocab size fit in 16GB unified memory -- see
    README Limitations for the run that didn't, before this fix.
    """
    ref_chosen = sequence_logps(
        ref_model, batch["chosen_ids"], batch["chosen_prompt_lens"], batch["chosen_seq_lens"]
    )
    ref_rejected = sequence_logps(
        ref_model,
        batch["rejected_ids"],
        batch["rejected_prompt_lens"],
        batch["rejected_seq_lens"],
    )
    mx.eval(ref_chosen, ref_rejected)
    mx.clear_cache()
    return ref_chosen, ref_rejected


def dpo_loss_and_metrics(
    policy_model,
    batch: dict[str, mx.array],
    ref_chosen: mx.array,
    ref_rejected: mx.array,
    beta: float,
):
    pol_chosen = sequence_logps(
        policy_model, batch["chosen_ids"], batch["chosen_prompt_lens"], batch["chosen_seq_lens"]
    )
    pol_rejected = sequence_logps(
        policy_model,
        batch["rejected_ids"],
        batch["rejected_prompt_lens"],
        batch["rejected_seq_lens"],
    )

    pi_logratio = pol_chosen - pol_rejected
    ref_logratio = ref_chosen - ref_rejected
    logits = beta * (pi_logratio - ref_logratio)
    loss = -nn.log_sigmoid(logits).mean()

    chosen_reward = beta * (pol_chosen - ref_chosen)
    rejected_reward = beta * (pol_rejected - ref_rejected)
    accuracy = (chosen_reward > rejected_reward).astype(mx.float32).mean()
    margin = (chosen_reward - rejected_reward).mean()

    metrics = {
        "reward_accuracy": accuracy,
        "reward_margin": margin,
        "chosen_reward": chosen_reward.mean(),
        "rejected_reward": rejected_reward.mean(),
    }
    return loss, metrics


def train_dpo(
    policy_model,
    ref_model,
    tokenizer,
    train_records: list[dict],
    val_records: list[dict] | None,
    args: DPOTrainingArgs,
    log_path: Path | None = None,
) -> list[DPOStepMetrics]:
    for r in train_records:
        validate_dpo_record(r)

    # Cap mlx's wired-memory usage to the OS-recommended working set, and
    # eagerly clear its allocator cache every step -- mirrors what
    # mlx_lm's own SFT trainer does (mlx_lm/tuner/trainer.py), and is
    # what keeps this from swapping itself into a stall at this vocab
    # size. See compute_ref_logps() docstring for the other half of the
    # memory fix.
    if mx.metal.is_available():
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])

    ref_model.eval()
    policy_model.train()

    optimizer = optim.Adam(learning_rate=args.learning_rate)

    def loss_fn(model, batch, ref_chosen, ref_rejected):
        loss, metrics = dpo_loss_and_metrics(model, batch, ref_chosen, ref_rejected, args.beta)
        return loss, metrics

    loss_and_grad = nn.value_and_grad(policy_model, loss_fn)

    rng = np.random.default_rng(args.seed)
    history: list[DPOStepMetrics] = []
    log_lines = []

    n = len(train_records)
    order = rng.permutation(n)
    cursor = 0
    t0 = time.time()

    for it in range(1, args.iters + 1):
        if cursor + args.batch_size > n:
            order = rng.permutation(n)
            cursor = 0
        idx = order[cursor : cursor + args.batch_size]
        cursor += args.batch_size
        batch_records = [train_records[i] for i in idx]

        batch = build_padded_pair_batch(tokenizer, batch_records, args.max_seq_length)
        ref_chosen, ref_rejected = compute_ref_logps(ref_model, batch)
        (loss, metrics), grad = loss_and_grad(policy_model, batch, ref_chosen, ref_rejected)
        optimizer.update(policy_model, grad)
        mx.eval(policy_model.parameters(), optimizer.state, loss)
        mx.clear_cache()

        if it % args.steps_per_report == 0 or it == 1 or it == args.iters:
            m = DPOStepMetrics(
                iteration=it,
                loss=float(loss.item()),
                reward_accuracy=float(metrics["reward_accuracy"].item()),
                reward_margin=float(metrics["reward_margin"].item()),
                chosen_reward=float(metrics["chosen_reward"].item()),
                rejected_reward=float(metrics["rejected_reward"].item()),
            )
            history.append(m)
            line = (
                f"iter {m.iteration}/{args.iters} loss={m.loss:.4f} "
                f"reward_acc={m.reward_accuracy:.3f} margin={m.reward_margin:.4f} "
                f"chosen_r={m.chosen_reward:.4f} rejected_r={m.rejected_reward:.4f} "
                f"elapsed={time.time()-t0:.1f}s"
            )
            print(line)
            log_lines.append(line)

        if val_records and (it % args.steps_per_eval == 0 or it == args.iters):
            val_metrics = evaluate_dpo(
                policy_model, ref_model, tokenizer, val_records, args
            )
            line = (
                f"  [val @ iter {it}] loss={val_metrics['loss']:.4f} "
                f"reward_acc={val_metrics['reward_accuracy']:.3f}"
            )
            print(line)
            log_lines.append(line)
            policy_model.train()

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            f.write("\n".join(log_lines) + "\n")

    return history


def evaluate_dpo(
    policy_model, ref_model, tokenizer, records: list[dict], args: DPOTrainingArgs
) -> dict[str, float]:
    policy_model.eval()
    losses, accs = [], []
    n_batches = 0
    for i in range(0, len(records) - args.batch_size + 1, args.batch_size):
        if n_batches >= args.val_batches:
            break
        batch_records = records[i : i + args.batch_size]
        batch = build_padded_pair_batch(tokenizer, batch_records, args.max_seq_length)
        ref_chosen, ref_rejected = compute_ref_logps(ref_model, batch)
        loss, metrics = dpo_loss_and_metrics(policy_model, batch, ref_chosen, ref_rejected, args.beta)
        mx.eval(loss)
        losses.append(float(loss.item()))
        accs.append(float(metrics["reward_accuracy"].item()))
        n_batches += 1
        mx.clear_cache()
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "reward_accuracy": float(np.mean(accs)) if accs else float("nan"),
    }


def save_dpo_adapter(policy_model, adapter_path: Path, num_layers: int, lora_parameters: dict) -> None:
    adapter_path.mkdir(parents=True, exist_ok=True)
    params = dict(tree_flatten(policy_model.trainable_parameters()))
    mx.save_safetensors(str(adapter_path / "adapters.safetensors"), params)
    config = {
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": lora_parameters,
    }
    with open(adapter_path / "adapter_config.json", "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)
