# 08.2 Preference Data and Reward Models

## Purpose

Preference learning teaches a model which outputs are better, not only which
output to imitate.

Supervised fine-tuning says:

```text
Given this prompt, copy this target answer.
```

Preference learning says:

```text
Given this prompt, answer A is better than answer B.
```

That difference matters. Many important qualities are hard to express as one
perfect target response:

- helpfulness
- harmlessness
- factuality
- calibration
- concision
- refusal quality
- style fit
- tool-use judgment
- following ambiguous user intent

A preference pair lets the dataset teach a direction of improvement even when
there are many acceptable answers.

## Where This Fits in Alignment Training

A common RLHF-style pipeline is:

```text
pre-trained model
-> supervised fine-tuned model
-> preference data
-> reward model
-> policy optimization with KL control
```

In practice, modern systems often use variants:

- RLHF: reinforcement learning from human feedback
- RLAIF: reinforcement learning from AI feedback
- DPO-style direct preference objectives
- reward-model reranking
- rejection sampling against a reward model
- constitutional or rubric-guided critique data

The common ingredient is comparative feedback.

## Preference Records

A basic preference record has this shape:

```text
prompt
chosen response
rejected response
metadata
```

Example:

```text
prompt:
Explain why the sky is blue to a middle-school student.

chosen:
Sunlight contains many colors. Air molecules scatter blue light more than red
light, so more blue light reaches your eyes from all directions in the sky.

rejected:
The sky is blue because the ocean reflects into the air.

metadata:
criterion = factuality + age-appropriate explanation
source_model_chosen = model_a
source_model_rejected = model_b
labeler_id = hidden
timestamp = 2026-05-11
```

The model should learn that the chosen response is better for this prompt under
the stated criterion.

## What the Pair Actually Teaches

A pair does not say:

```text
The chosen answer is perfect.
```

It says:

```text
The chosen answer is better than the rejected answer for this prompt.
```

That distinction is essential. A chosen answer may still have problems. It may
only be less wrong, less unsafe, less vague, or less verbose than the alternative.

When building datasets, write down what each pair is meant to teach:

```text
pair 1 teaches factual correction
pair 2 teaches concise refusal
pair 3 teaches not fabricating citations
pair 4 teaches asking a clarifying question
pair 5 teaches using the provided document instead of prior knowledge
```

If you cannot explain the lesson of the pair, the pair may add noise.

## Ranking vs Pairwise Comparisons

Some datasets ask labelers to rank several responses:

```text
best > second best > third best > worst
```

A ranking can be converted into multiple pairwise comparisons:

```text
best preferred over second best
best preferred over third best
best preferred over worst
second best preferred over third best
second best preferred over worst
third best preferred over worst
```

This creates more training pairs, but those pairs are not fully independent
because they came from the same prompt and same original ranking.

## Reward Models

A reward model predicts a scalar score for a prompt-response pair.

```text
reward_model(prompt, response) -> score
```

The score is not an objective truth value. It is a learned proxy for preference.

For one prompt with two candidate responses:

```text
r_chosen = reward_model(prompt, chosen)
r_rejected = reward_model(prompt, rejected)
```

Training wants:

```text
r_chosen > r_rejected
```

The absolute scores are usually less important than the difference:

```text
margin = r_chosen - r_rejected
```

If the margin is positive and large, the model strongly prefers the chosen
answer. If the margin is near zero, the model is uncertain. If the margin is
negative, the reward model ranks the pair incorrectly.

## Bradley-Terry Preference Model

A common mathematical model for pairwise preferences is the Bradley-Terry model.

It converts two reward scores into a probability that the chosen response is
preferred:

```text
P(chosen preferred) = sigmoid(r_chosen - r_rejected)
```

where:

```text
sigmoid(x) = 1 / (1 + exp(-x))
```

Worked example:

```text
r_chosen = 2.0
r_rejected = 0.5
margin = 2.0 - 0.5 = 1.5
```

Then:

```text
P(chosen preferred) = sigmoid(1.5)
                    ~= 0.818
```

The reward model assigns about 82% probability that the chosen answer should win.

If:

```text
r_chosen = 0.5
r_rejected = 2.0
margin = -1.5
```

then:

```text
P(chosen preferred) = sigmoid(-1.5)
                    ~= 0.182
```

The model is confidently wrong on this pair.

## Pairwise Loss

The usual pairwise loss is negative log probability of the chosen response
winning:

```text
loss = -log(sigmoid(r_chosen - r_rejected))
```

If the chosen score is much higher, the loss is small.

```text
margin = 3
sigmoid(3) ~= 0.953
loss = -log(0.953) ~= 0.048
```

If the scores are tied, the model is uncertain.

```text
margin = 0
sigmoid(0) = 0.5
loss = -log(0.5) ~= 0.693
```

If the rejected score is higher, the loss is large.

```text
margin = -3
sigmoid(-3) ~= 0.047
loss = -log(0.047) ~= 3.05
```

Gradient descent pushes the margin upward by increasing `r_chosen`, decreasing
`r_rejected`, or both.

## Reward Model Architecture

For language models, a reward model is often built from a transformer backbone
plus a scalar head.

Conceptually:

```text
tokens = tokenize(prompt + response)
hidden_states = transformer(tokens)
final_hidden = hidden_states at final response token
reward = linear(final_hidden)
```

Shapes:

```text
tokens: (batch, sequence)
hidden_states: (batch, sequence, hidden_dim)
final_hidden: (batch, hidden_dim)
reward: (batch)
```

During pairwise training:

```text
chosen_reward: (batch)
rejected_reward: (batch)
margin = chosen_reward - rejected_reward
loss = mean(-log(sigmoid(margin)))
```

## Data Quality Is the Main Event

Preference learning is not magic. It amplifies the preferences in the dataset.

High-quality preference data should specify:

- the user intent
- the evaluation criterion
- what makes the chosen response better
- what makes the rejected response worse
- whether the prompt is safety-sensitive
- whether outside knowledge or provided context should dominate
- whether the answer should refuse, answer, ask a question, or use a tool

Weak labels produce weak reward models.

## Labeling Criteria

Do not ask annotators only:

```text
Which response is better?
```

That question is underspecified.

Use explicit dimensions:

- instruction following
- factual correctness
- completeness
- concision
- clarity
- calibrated uncertainty
- citation faithfulness
- harmlessness
- privacy preservation
- tool-use correctness

For example:

```text
Prefer the response that answers using only the provided document.
Penalize unsupported facts even if they sound plausible.
If neither response is supported, prefer the one that says it cannot determine
the answer from the document.
```

The label is more useful when the criterion is clear.

## Preference Data Failure Modes

### Verbosity Bias

Labelers may prefer longer answers because they look more helpful.

Failure:

```text
The reward model learns "longer is better."
```

Mitigation:

- include concise high-quality chosen answers
- compare long weak answers against short strong answers
- measure reward as a function of response length
- evaluate with length-controlled comparisons

### Style Over Substance

A response can sound polished while being wrong.

Failure:

```text
The reward model learns confident formatting instead of correctness.
```

Mitigation:

- include factuality-specific labels
- require evidence checks
- include adversarial fluent-but-wrong rejected examples

### Annotator Bias

Preferences reflect the annotators, instructions, incentives, and context.

Failure:

```text
The model learns one group's unstated assumptions as if they were universal.
```

Mitigation:

- diversify annotators
- track disagreement
- separate objective criteria from subjective style preferences
- audit performance across user groups and domains

### Prompt-Format Artifacts

The model may learn artifacts of the data collection format.

Failure:

```text
Responses from model A always have a blank line before the final sentence, and
model A was usually preferred. The reward model learns the blank line.
```

Mitigation:

- randomize response order
- strip model-specific formatting artifacts
- blind annotators to source model
- evaluate on held-out generators

### Overoptimization

If a policy is optimized too hard against an imperfect reward model, it can find
responses that score high but are bad for humans.

Failure:

```text
reward goes up while human preference goes down
```

Mitigation:

- use KL penalties or reference-policy constraints
- limit optimization strength
- monitor held-out human preference
- retrain reward models with adversarial examples
- use multiple reward/evaluator models

## Reward Model Evaluation

Evaluate reward models before using them to optimize a policy.

Basic metrics:

```text
pairwise accuracy = fraction of held-out pairs where r_chosen > r_rejected
average margin = mean(r_chosen - r_rejected)
loss = mean(-log(sigmoid(margin)))
```

But accuracy is not enough.

Also inspect:

- performance by task type
- performance by safety category
- performance by response length
- performance by source model
- disagreement examples
- high-reward bad answers
- low-reward good answers
- calibration of preference probabilities

Reward model debugging should look like model debugging, not just metric
tracking.

## From Reward Models to RLHF

In RLHF, the reward model becomes the training signal for policy optimization.

Simplified objective:

```text
maximize reward_model(prompt, response)
while staying close to a reference model
```

The "stay close" part is important. Without it, the policy may drift into
strange outputs that exploit reward model weaknesses.

A common penalty is based on KL divergence:

```text
objective = reward - beta * KL(policy || reference_policy)
```

Intuition:

- reward encourages preferred behavior
- KL penalty discourages excessive drift
- beta controls the tradeoff

If `beta` is too small, reward hacking is easier. If `beta` is too large, the
model may barely change.

## Direct Preference Objectives

Modern preference tuning does not always train a separate reward model.

Direct Preference Optimization (DPO) uses preference pairs to update the policy
directly. The key idea is that, under a KL-regularized preference objective, the
optimal policy can be expressed in terms of a reward and a reference policy. DPO
turns that relationship into a classification-style loss over chosen/rejected
responses.

High-level DPO training record:

```text
prompt
chosen response
rejected response
reference model log probabilities
policy model log probabilities
```

High-level learning signal:

```text
increase relative log probability of chosen response
decrease relative log probability of rejected response
relative to the reference model
```

You do not need to implement DPO in this module, but you should understand why
it became influential: it uses the same kind of preference data while avoiding a
separate reward-model-then-RL loop.

## RLAIF and Constitutional Data

Human labels are expensive and sometimes difficult to scale. RLAIF replaces some
human preference labels with AI-generated preference labels.

Constitutional AI is one example:

```text
principles -> critique -> revision -> AI preference labels -> preference model
```

The key tradeoff:

- AI feedback can scale and enforce explicit principles.
- AI feedback can also inherit model blind spots and produce brittle supervision.

You should treat AI feedback as supervision with its own bias profile, not as
ground truth.

## Building a Toy Reward Model

Start with a deliberately tiny representation.

Example features:

```text
response_length
contains_refusal
contains_citation
contains_uncertainty_phrase
mentions_provided_context
```

Toy linear reward:

```text
reward = w_length * response_length
       + w_refusal * contains_refusal
       + w_citation * contains_citation
       + w_uncertainty * contains_uncertainty_phrase
       + b
```

Pairwise training:

```text
r_chosen = reward(features_chosen)
r_rejected = reward(features_rejected)
loss = -log(sigmoid(r_chosen - r_rejected))
```

This toy model is too weak for real alignment, but it is useful because you can
see exactly what shortcut it learns.

If the dataset always marks longer answers as chosen, `w_length` will become
positive even when length is not the real goal.

## Worked Toy Example

Suppose the only feature is response length:

```text
reward(response) = w * length
```

Preference pair:

```text
chosen length = 20
rejected length = 5
```

If `w = 0.1`:

```text
r_chosen = 0.1 * 20 = 2.0
r_rejected = 0.1 * 5 = 0.5
margin = 1.5
loss = -log(sigmoid(1.5)) ~= 0.201
```

The model learns that longer is better.

Now add a counterexample:

```text
chosen length = 6
rejected length = 40
```

This pair teaches that length alone is not sufficient. Good preference datasets
need these counterexamples.

## Practical Dataset Checks

Before training, compute:

- number of prompts
- number of preference pairs
- average chosen length
- average rejected length
- win rate by source model
- duplicate prompt rate
- duplicate response rate
- labeler agreement rate
- category distribution
- safety-sensitive prompt count

After training, inspect:

- top-scoring responses
- bottom-scoring responses
- reward vs length
- reward vs source model
- reward on adversarial examples
- held-out pairwise accuracy
- examples where reward disagrees with humans

## What Good Understanding Looks Like

You understand this lesson when you can explain:

- why preference pairs are comparative rather than absolute
- how a reward model turns a response into a scalar
- why pairwise loss uses `r_chosen - r_rejected`
- how the Bradley-Terry model maps reward margins to preference probabilities
- why reward model accuracy is not enough
- how reward hacking can happen
- why RLHF usually needs a reference-policy or KL constraint
- how DPO uses preference data without a separate reward model
- why AI-generated preference labels are scalable but risky

## Research Trail

These papers are good anchors for the modern preference-learning stack:

- Christiano et al., 2017, "Deep reinforcement learning from human preferences":
  introduces learning reward functions from human comparisons in RL settings.
  https://arxiv.org/abs/1706.03741
- Ziegler et al., 2019, "Fine-Tuning Language Models from Human Preferences":
  applies preference-based reward modeling to language model behavior.
  https://arxiv.org/abs/1909.08593
- Stiennon et al., 2020, "Learning to summarize with human feedback": trains a
  reward model from summary comparisons and optimizes with RL.
  https://arxiv.org/abs/2009.01325
- Ouyang et al., 2022, "Training language models to follow instructions with
  human feedback": the InstructGPT pipeline combining SFT, preference data,
  reward modeling, and PPO.
  https://arxiv.org/abs/2203.02155
- Bai et al., 2022, "Training a Helpful and Harmless Assistant with
  Reinforcement Learning from Human Feedback": preference modeling for helpful
  and harmless assistants.
  https://arxiv.org/abs/2204.05862
- Bai et al., 2022, "Constitutional AI: Harmlessness from AI Feedback":
  preference and critique data generated from principles and AI feedback.
  https://arxiv.org/abs/2212.08073
- Rafailov et al., 2023, "Direct Preference Optimization: Your Language Model is
  Secretly a Reward Model": direct policy optimization from chosen/rejected
  pairs.
  https://arxiv.org/abs/2305.18290

## Practice

1. Write five preference records with `prompt`, `chosen`, `rejected`, and
   `criterion`.
2. For each pair, write one sentence explaining what the pair teaches.
3. Create one pair where the chosen answer is shorter than the rejected answer.
4. Create one pair where the polished answer is rejected because it is factually
   wrong.
5. Compute pairwise loss for margins `3`, `0`, and `-3`.
6. Explain why high pairwise accuracy may still hide reward hacking risk.
7. Design a held-out test set for verbosity bias.
8. Explain the difference between reward-model-based RLHF and DPO.

## Project Checkpoint

Train a toy reward model with pairwise loss and inspect failure cases.

Deliverables:

- a preference dataset with at least 30 pairs
- clear criteria for each preference category
- feature extraction or a small text model
- pairwise loss implementation
- training curve
- held-out pairwise accuracy
- reward-vs-length analysis
- five false positives where the reward model scores a bad answer too high
- five false negatives where the reward model scores a good answer too low
- a short note explaining what shortcut the reward model learned
