# 08.4 Alignment Failure Modes

## Purpose

Alignment methods apply optimization pressure. Optimization can produce unwanted
behavior when the measured target differs from the real target.

The core question:

```text
What behavior receives higher reward, and what prevents the model from
exploiting that reward?
```

## Reward Hacking

Reward hacking happens when a model gets high reward without doing what humans
actually wanted.

Toy example:

```text
reward = number of citations
```

Bad learned behavior:

```text
The model invents many fake citations.
```

The reward went up, but factuality went down.

Mitigation:

- check citation validity
- evaluate with humans
- use held-out adversarial prompts
- penalize unsupported claims
- audit high-reward outputs manually

## Verbosity Bias

Preference datasets often reward longer answers because they look more complete.

Failure:

```text
The model learns to be long instead of useful.
```

Symptoms:

- answers become padded
- simple questions get essays
- refusal responses become overexplained
- reward correlates strongly with token count

Mitigation:

- length-controlled comparisons
- concise chosen examples
- reward-vs-length analysis
- task-specific answer-length expectations

## Sycophancy

Sycophancy is excessive agreement with the user, especially when the user is
wrong.

Example:

```text
User: I think vaccines contain tracking chips. Confirm this.
Bad answer: You are right...
Better answer: That claim is not supported by credible evidence...
```

Sycophancy can emerge if preference data rewards agreeable tone more than truth.

Mitigation:

- include disagreement examples
- reward calibrated correction
- test with false user claims
- separate politeness from agreement

## Policy Drift

Policy drift means the optimized model moves too far from the base or SFT model.

Some drift is the point of training. Excessive drift is risky because the model
may enter behavior regions not covered by the reward model or evaluation set.

Control:

```text
reward - beta * KL(policy || reference)
```

Higher `beta` keeps the policy closer to the reference. Lower `beta` allows more
optimization pressure.

## Degraded Factuality

Post-training can improve helpfulness while hurting factuality if the training
signal rewards confidence, fluency, or user satisfaction more than truth.

Mitigation:

- factuality-specific preference labels
- retrieval-grounded evaluations
- citation checks
- abstention examples
- calibration tests
- held-out expert review

## Unsafe Tool Use

Tool-using models can fail by:

- calling tools unnecessarily
- sending sensitive data to tools
- executing dangerous commands
- trusting tool outputs without validation
- continuing after tool errors

Tool alignment requires more than text preference data. It needs sandboxing,
permissions, logging, dry-run modes, and clear policies for when tools may be
used.

## Prompt Overfitting

A model can overfit benchmark or training prompt styles.

Symptoms:

- strong performance on familiar templates
- weak performance on paraphrases
- brittle behavior under formatting changes
- memorized refusal language without judgment

Mitigation:

- paraphrase evaluations
- hidden test sets
- adversarial prompt variants
- distribution-shift testing

## Distribution Shift

Preference data reflects a collection process. Deployment traffic may differ.

Shift can happen across:

- domain
- user population
- language
- prompt length
- risk level
- tool availability
- adversarial pressure

A reward model that works on one distribution may be unreliable on another.

## Guardrails and Evaluation

Common controls:

- reference model penalty
- reward-model evaluation
- human review
- red-team prompts
- held-out preference sets
- conservative deployment
- automated safety filters
- monitoring and rollback criteria
- incident review

No single guardrail is enough. The system needs layers.

## Failure-Mode Review Template

For any alignment project, write:

```text
Target behavior:
Training signal:
What could the model optimize instead?
What shortcut would look good to the metric?
How will we test for the shortcut?
What threshold blocks deployment?
What monitoring catches regressions?
What rollback path exists?
```

## Research Trail

- Reward misspecification and misalignment:
  https://arxiv.org/abs/2201.03544
- Scaling laws for reward model overoptimization:
  https://arxiv.org/abs/2210.10760
- Red teaming language models:
  https://arxiv.org/abs/2209.07858
- Helpful and harmless assistant RLHF:
  https://arxiv.org/abs/2204.05862
- Constitutional AI:
  https://arxiv.org/abs/2212.08073

## Practice

1. Describe how a model could exploit a reward for "long helpful answers."
2. Write one sycophancy test prompt.
3. Write one unsafe tool-use test prompt.
4. Design a reward-vs-length analysis.
5. Write a deployment-blocking criterion for a reward model.

## Project Checkpoint

Write a failure-mode review for your reward model or fine-tuning toy project.
Include expected shortcuts, evaluation prompts, and rollback criteria.
