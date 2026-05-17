# 08.3 Reinforcement Learning Foundations

## Purpose

Reinforcement learning optimizes actions using rewards. Alignment systems borrow
RL concepts when they optimize model behavior against human or model feedback.

You do not need to master every RL algorithm before understanding RLHF. You do
need the core vocabulary:

```text
policy chooses action
environment returns reward
training increases actions that led to good outcomes
```

## Core Terms

- state: current situation
- action: choice made by the policy
- reward: scalar feedback after an action or trajectory
- policy: rule or model that chooses actions
- return: accumulated reward
- value: expected future return from a state
- advantage: how much better an outcome was than expected

For a language model:

```text
state = prompt + generated tokens so far
action = next token, or sometimes a whole sampled response
policy = language model distribution
reward = human score, reward model score, or evaluator score
```

## Bandits First

A bandit is the smallest useful RL setting:

```text
choose action -> receive reward
```

There is no long sequence of states. You choose one action and observe one
reward.

Example:

```text
action A gives reward 1 with probability 0.7
action B gives reward 1 with probability 0.4
action C gives reward 1 with probability 0.1
```

The learner must discover that A is best while still exploring enough to avoid
locking onto a bad action too early.

## Exploration vs Exploitation

Exploitation:

```text
choose the action that currently looks best
```

Exploration:

```text
try actions that may be worse so you can learn whether they are actually better
```

In language-model training, exploration corresponds to sampling model outputs.
If you only sample safe, familiar outputs, you may never learn about better
responses. If you explore too aggressively, you may generate low-quality or
unsafe outputs.

## Policy Gradient Intuition

Policy-gradient methods update the policy using sampled actions and rewards.

Plain-English rule:

```text
increase probability of actions that did better than expected
decrease probability of actions that did worse than expected
```

The "better than expected" part is the advantage:

```text
advantage = observed return - expected return
```

If advantage is positive, push the action probability up. If advantage is
negative, push it down.

## Why Value Models Help

Raw rewards can be noisy. A value model estimates expected return.

```text
value(state) = expected future reward from this state
```

Then:

```text
advantage = actual outcome - value estimate
```

This reduces variance because the policy update is based on whether the sampled
outcome was better or worse than expected, not only whether the reward was large.

## PPO in One Page

Proximal Policy Optimization, or PPO, is a policy-gradient method designed to
avoid overly large policy updates.

It uses:

- sampled rollouts
- reward or reward-model scores
- value estimates
- advantages
- a clipped objective
- often a KL penalty or reference-model constraint

Why clipping matters:

```text
If an update changes the policy too much at once, training can become unstable.
```

PPO limits how far the new policy can move from the old policy on each update.

## RLHF Mapping

In RLHF for language models:

```text
prompt -> policy samples response -> reward model scores response -> optimizer updates policy
```

The policy is usually initialized from an SFT model. The reward model is trained
from preferences. The reference model is often the SFT model or another frozen
checkpoint.

The optimization target often looks like:

```text
maximize reward - beta * KL(policy || reference)
```

The KL term discourages the model from drifting too far from the reference model.

## Why RLHF Is Fragile

RLHF can fail if:

- the reward model has shortcuts
- the policy overoptimizes the reward model
- KL penalty is too weak or too strong
- reward normalization is unstable
- sampling distribution shifts too quickly
- the value model is poor
- evaluation only tracks reward, not human preference

This is why direct preference methods and rejection-sampling methods are often
considered alongside PPO.

## Research Trail

- REINFORCE foundation: https://link.springer.com/article/10.1007/BF00992696
- PPO: https://arxiv.org/abs/1707.06347
- Deep RL from Human Preferences: https://arxiv.org/abs/1706.03741
- InstructGPT RLHF pipeline: https://arxiv.org/abs/2203.02155
- Helpful and Harmless Assistant RLHF: https://arxiv.org/abs/2204.05862

## Practice

1. Implement a three-arm bandit and track action probabilities.
2. Add epsilon-greedy exploration.
3. Add a softmax policy over action logits.
4. Explain reward, return, value, and advantage using your bandit.
5. Write a note mapping bandit concepts to language-model response optimization.

## Project Checkpoint

Write a note mapping bandit concepts to language-model response optimization and
explain what extra machinery PPO adds.
