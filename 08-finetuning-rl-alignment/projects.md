# Module 8 Projects

## Project 8.1: Instruction Fine-Tuning Dataset and Training Plan

Design a small instruction fine-tuning dataset and a training plan.

You may train a tiny model, fine-tune with a library, or produce a precise design
document if compute is limited.

Deliverables:

- dataset schema
- at least 50 prompt-response examples or a generator that creates them
- chat template
- loss masking explanation
- train/validation split
- before/after examples if training is performed
- validation prompts
- failure cases
- one paragraph explaining what behavior SFT can teach
- one paragraph explaining what behavior SFT cannot reliably teach

## Project 8.2: LoRA Concept Implementation

Implement a linear layer with a frozen base weight and a trainable low-rank
update.

Core equation:

```text
y = x @ W_frozen + scale * x @ A @ B
```

Deliverables:

- base linear layer
- low-rank matrices `A` and `B`
- trainable parameter count comparison
- small fitting task
- training curve
- experiment with at least two ranks
- explanation of when low rank is enough and when it may fail
- link to LoRA and QLoRA papers in your notes

## Project 8.3: Reward Model Toy

Train a small reward model to score preferred responses higher than rejected
responses.

Deliverables:

- at least 30 preference pairs
- documented preference criteria
- pairwise loss implementation
- held-out pairwise accuracy
- reward-vs-length plot or table
- five high-reward bad responses
- five low-reward good responses
- analysis of at least one shortcut the model learned
- mitigation plan for the shortcut

Minimum pairwise loss:

```text
loss = -log(sigmoid(r_chosen - r_rejected))
```

## Project 8.4: Bandit to RLHF Notes

Implement a bandit policy-gradient learner, then write a design note mapping the
toy setting to language-model response optimization.

Deliverables:

- bandit environment
- policy representation
- reward tracking
- exploration strategy
- policy-gradient update
- plot or table of action probabilities over time
- explanation of reward, value, advantage, and policy
- mapping from bandit actions to language-model responses
- explanation of what PPO adds:

```text
value model
advantage estimation
clipped objective
KL or drift control
rollout sampling
```

## Project 8.5: Preference Optimization Design Review

Write a technical design review comparing reward-model RLHF, DPO-style direct
preference optimization, and RLAIF for one product scenario.

Choose one:

- coding assistant
- medical information assistant
- customer-support assistant
- research summarizer
- tool-using workflow agent

Your review must include:

- target behavior
- data sources
- preference criteria
- labeler or evaluator instructions
- reward model or direct objective choice
- drift-control strategy
- safety evaluation
- factuality evaluation
- red-team prompts
- monitoring plan
- expected failure modes
- rollback criteria

The goal is not to pick the fanciest method. The goal is to justify an alignment
training plan with clear risks and measurements.
