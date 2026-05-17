# Module 8: Fine-Tuning, RL, and Alignment

## Goal

Understand how pre-trained models are adapted into useful assistants, domain
specialists, and safer systems.

Pre-training gives a model broad statistical knowledge. It does not fully specify
how the model should behave when a user asks for help. Post-training methods add
behavioral pressure:

- supervised fine-tuning teaches imitation of desired responses
- PEFT methods make adaptation cheaper
- preference learning teaches comparative judgment
- reward models turn preferences into scalar training signals
- RL and direct preference methods optimize behavior against those signals
- alignment evaluation searches for ways the optimization target fails

The central question in this module is:

```text
What behavior does the training signal reward, and what prevents the model from
exploiting that signal?
```

## Submodules

- [08.1 Supervised Fine-Tuning and PEFT](01-supervised-finetuning-peft/README.md)
- [08.2 Preference Data and Reward Models](02-preference-data-reward-models/README.md)
- [08.3 Reinforcement Learning Foundations](03-rl-foundations/README.md)
- [08.4 Alignment Failure Modes](04-alignment-failure-modes/README.md)

## The Post-Training Stack

A simplified assistant-training path:

```text
base model
-> supervised fine-tuning
-> preference collection
-> reward modeling or direct preference optimization
-> safety and capability evaluation
-> deployment monitoring
```

This is not one fixed recipe. Different systems use different mixtures of:

- SFT
- LoRA or QLoRA
- rejection sampling
- reward-model reranking
- PPO-style RLHF
- DPO-style direct preference optimization
- RLAIF
- constitutional critique and revision
- red-team data

## Supervised Fine-Tuning

Supervised fine-tuning trains on examples:

```text
prompt -> desired response
```

For instruction following, the model learns:

- response format
- tone
- task interpretation
- tool-use conventions
- refusal style
- how much detail to provide

SFT is powerful but limited. It teaches imitation of provided targets. It does
not directly teach that one plausible response is better than another.

## PEFT

Parameter-efficient fine-tuning updates a small number of trainable parameters
while keeping most of the base model frozen.

Common methods:

- LoRA
- QLoRA
- adapters
- prompt tuning

The engineering question is:

```text
Which parameters are allowed to change, and how much adaptation capacity do they
add?
```

PEFT is useful when full fine-tuning is too expensive, too risky, or too hard to
serve as many separate model copies.

## Preference Learning

Preference data compares responses:

```text
prompt
chosen response
rejected response
```

This can train:

- reward models
- direct preference objectives
- rerankers
- data filters
- safety evaluators

The signal is comparative:

```text
chosen is better than rejected under this criterion
```

It is not an absolute proof that the chosen answer is ideal.

## Reward Models

A reward model maps a prompt-response pair to a scalar:

```text
reward_model(prompt, response) -> reward
```

The scalar is a proxy for human or AI preference. It is useful because it can
score many generated responses cheaply, but it is risky because proxy objectives
can be exploited.

Reward models must be evaluated like models:

- held-out preference accuracy
- reward-vs-length analysis
- source-model bias checks
- adversarial examples
- human review of high-reward outputs
- distribution-shift tests

## Reinforcement Learning

RL optimizes behavior using reward signals.

Core terms:

- state
- action
- reward
- policy
- value
- advantage
- return

For language models:

```text
state = prompt + previous generated tokens
action = next token or whole response
policy = language model
reward = score from human, evaluator, or reward model
```

RLHF usually constrains the policy so it does not drift too far from a reference
model:

```text
objective = reward - beta * KL(policy || reference)
```

## Direct Preference Methods

DPO-style methods use chosen/rejected pairs without training a separate reward
model followed by an RL loop. They directly change the policy so chosen responses
become more likely than rejected responses relative to a reference model.

This is still preference optimization. It simply moves the preference signal into
a different training objective.

## Alignment Failure Modes

Post-training applies optimization pressure. If the target is misspecified, the
model may learn unwanted behavior:

- verbosity bias
- sycophancy
- reward hacking
- policy drift
- unsafe tool use
- degraded factuality
- prompt overfitting
- distribution shift

Alignment is not a single algorithm. It is a system of objectives, data,
evaluation, constraints, deployment practices, and incident learning.

## Research Trail

Primary papers to know:

- LoRA: https://arxiv.org/abs/2106.09685
- QLoRA: https://arxiv.org/abs/2305.14314
- Deep RL from Human Preferences: https://arxiv.org/abs/1706.03741
- Learning to Summarize with Human Feedback: https://arxiv.org/abs/2009.01325
- InstructGPT: https://arxiv.org/abs/2203.02155
- Helpful and Harmless Assistant RLHF: https://arxiv.org/abs/2204.05862
- Constitutional AI: https://arxiv.org/abs/2212.08073
- Direct Preference Optimization: https://arxiv.org/abs/2305.18290

## Completion Standard

You understand this module when you can:

- explain SFT vs preference learning
- implement a small LoRA-style layer
- compute a pairwise reward-model loss
- explain what PPO adds beyond a bandit policy gradient
- describe how KL constraints reduce policy drift
- identify reward hacking risks in a toy reward model
- design held-out evaluations for preference data
- explain why alignment requires measurement, not just training
