"""Before/after evaluation: SFT-only checkpoint vs. SFT+DPO checkpoint.

Primary metric -- preference accuracy on the held-out DPO test split
(data/dpo/test.jsonl, never seen during SFT or DPO training or
hyperparameter selection): for each (prompt, chosen, rejected) triple,
does the model assign a higher summed log-probability to the chosen
completion than the rejected one? This is the standard DPO "reward
accuracy" metric, just computed directly from log-likelihoods instead of
a separately trained reward model, and it doesn't require an LLM judge or
any other component that could itself be unreliable at this model scale.

Secondary metric -- directness of *freely generated* completions on the
same held-out prompts, scored by preftune.scoring's filler-opener
heuristic. This checks whether the preference-tuned model's own
generations changed in the direction the training data implies (fewer
"Sure, I'd be happy to help!" openers), not just its internal
log-likelihood ranking of pre-written text.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from .data import build_dpo_prompt_messages
from .dpo import build_padded_pair_batch, sequence_logps
from .scoring import mean_directness


@dataclass
class PreferenceEvalResult:
    n_pairs: int
    accuracy: float
    mean_margin: float
    per_pair_margins: list[float]


def preference_accuracy(
    model, tokenizer, pairs: list[dict], max_seq_length: int = 512, batch_size: int = 8
) -> PreferenceEvalResult:
    """Fraction of held-out pairs where logp(chosen) > logp(rejected)."""
    model.eval()
    margins: list[float] = []
    for i in range(0, len(pairs), batch_size):
        batch_records = pairs[i : i + batch_size]
        batch = build_padded_pair_batch(tokenizer, batch_records, max_seq_length)
        chosen_lp = sequence_logps(
            model, batch["chosen_ids"], batch["chosen_prompt_lens"], batch["chosen_seq_lens"]
        )
        rejected_lp = sequence_logps(
            model,
            batch["rejected_ids"],
            batch["rejected_prompt_lens"],
            batch["rejected_seq_lens"],
        )
        margin = chosen_lp - rejected_lp
        mx.eval(margin)
        margins.extend(float(x) for x in margin.tolist())
        mx.clear_cache()

    n = len(margins)
    n_correct = sum(1 for m in margins if m > 0)
    return PreferenceEvalResult(
        n_pairs=n,
        accuracy=n_correct / n if n else float("nan"),
        mean_margin=sum(margins) / n if n else float("nan"),
        per_pair_margins=margins,
    )


def generate_completions(
    model, tokenizer, prompts: list[str], max_tokens: int = 100
) -> list[str]:
    """Greedy-ish sampling generations for a list of held-out prompts."""
    from mlx_lm import generate as mlx_generate
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=0.0)
    outputs = []
    for prompt in prompts:
        rendered = tokenizer.apply_chat_template(
            build_dpo_prompt_messages(prompt), add_generation_prompt=True
        )
        text = mlx_generate(
            model,
            tokenizer,
            prompt=rendered,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        outputs.append(text)
    return outputs


def directness_eval(
    model, tokenizer, prompts: list[str], max_tokens: int = 100
) -> dict:
    completions = generate_completions(model, tokenizer, prompts, max_tokens=max_tokens)
    return {
        "mean_directness": mean_directness(completions),
        "completions": completions,
    }
