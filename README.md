# Nemotron RL Hackathon

Reward-shaped reasoning alignment for the NVIDIA Nemotron reasoning challenge, built around a lightweight LoRA pipeline and a GRPO-style reinforcement learning recipe.

This repo is designed for teams targeting both leaderboard performance and the `Best RL Method` open contribution award.

## Overview

The benchmark scores generated answers, not hidden reasoning states. That means a model can fail by:

- reaching the wrong answer,
- formatting the right answer badly,
- generating multiple conflicting answers so the extractor picks the wrong one.

This project treats the challenge as a reinforcement learning problem. Instead of only imitating solutions, we optimize the policy for the thing the competition actually measures: correct, extractable final answers.

## Method

The core training story is:

1. Start from the shared Nemotron base model.
2. Optionally run a short supervised warm start to stabilize response structure.
3. Use a GRPO-style RL loop with multiple sampled completions per prompt.
4. Reward exact answer correctness most heavily.
5. Add small auxiliary rewards for exactly one `\boxed{}` answer, concise outputs, and stable answer formatting.
6. Export a rank-32-or-smaller LoRA adapter and package it as `submission.zip`.

This makes the method easy to explain, easy to ablate, and directly aligned with the public evaluation metric.

## Files

- `nemotron_rl_reasoning_notebook.ipynb`: Kaggle and Colab friendly notebook for data prep, validation, reward design, training sketch, and submission packaging.
- `nemotron_rl_colab_notebook.ipynb`: Colab-first prep notebook for artifact export and smoke testing.
- `nemotron_rl_utils.py`: helper utilities for prompt formatting, answer extraction, metric-style matching, reward shaping, and zip packaging.
- `HACKATHON_RL_WRITEUP.md`: public methodology draft for the competition notebook or solution write-up.
- `requirements.txt`: lightweight dependency list for a modern Python environment.
- `generate_synthetic_rationales.py`: builds a stronger SFT dataset with concise rationales and strict boxed-answer formatting.
- `nemotron_sft_train_v2.py`: stronger SFT baseline trainer for the synthetic-rationale dataset.
- `nemotron_rl_from_sft_v2.py`: GRPO-style RL starter that begins from the SFT adapter rather than the base model.

## Kaggle Workflow

1. Create a Kaggle notebook with a GPU runtime.
2. Add the competition dataset so `train.csv` and `test.csv` are available.
3. Copy this repo into the notebook environment or upload these files as a Kaggle dataset.
4. Install the dependencies from `requirements.txt`.
5. Run the notebook section by section.
6. Replace the placeholder base model string with the exact Nemotron checkpoint used for your experiments.
7. Train the LoRA adapter, validate locally, then zip the adapter into `submission.zip`.

## Recommended Experiment Plan

Start with the smallest useful ladder of experiments:

1. Prompt-only baseline
2. Concise-rationale SFT warm start
3. SFT + correctness-only RL
4. SFT + correctness + boxed-format RL
5. SFT + correctness + boxed-format + brevity RL

That sequence gives you a clean public ablation table and a much stronger award story than jumping directly to a single opaque run.

## What To Report Publicly

If you want a serious shot at the open contribution award, publish:

- validation accuracy on a held-out split,
- boxed-answer compliance rate,
- average generation length,
- reward ablations,
- a few qualitative failures that RL fixes over SFT.

The best narrative is not "RL made the model smarter." The better claim is "RL improved final-answer reliability under the benchmark’s extraction-based metric."

## Recommended Next Run

Use this order on paid GPU time:

1. Generate a concise-rationale SFT dataset from `train.csv`
2. Train a stronger SFT adapter with `nemotron_sft_train_v2.py`
3. Submit that SFT adapter as a baseline
4. Run `nemotron_rl_from_sft_v2.py` on a small subset
5. Scale RL only if correctness and boxed rewards become positive

## Repository Setup

Suggested repo structure:

```text
nemotron-rl-hackathon/
  README.md
  requirements.txt
  nemotron_rl_reasoning_notebook.ipynb
  nemotron_rl_utils.py
  HACKATHON_RL_WRITEUP.md
```

If you are publishing this on GitHub, make this repository public only after removing any private credentials, local paths, or heavyweight artifacts you do not want to share.

## Status

This repo is a strong starter kit, not a finished winning submission. The notebook and write-up are meant to help you move fast, stay reproducible, and present a credible RL contribution while you iterate on the actual training runs.
