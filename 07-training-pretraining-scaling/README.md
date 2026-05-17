# Module 7: Training, Pre-Training, and Scaling

## Goal

Understand how transformer models are trained, why training fails, and how model
quality changes as you scale data, parameters, context, and compute.

This module is where model building becomes systems work. A training run is not
just a loss function. It is a loop that coordinates:

- data loading
- tokenization
- batching
- masking
- forward computation
- loss computation
- backpropagation
- optimizer state
- precision choices
- checkpointing
- validation
- sampling
- throughput measurement
- failure recovery

The main question is:

```text
What exactly is being optimized, and can we prove the training system is doing
that instead of something accidentally easier?
```

## Submodules

- [07.1 Training Loop](01-training-loop/README.md)
- [07.2 Pre-Training Objectives](02-pretraining-objectives/README.md)
- [07.3 Optimization and Checkpointing](03-optimization-checkpointing/README.md)
- [07.4 Scaling and Distributed Intuition](04-scaling-distributed-intuition/README.md)

## Decoder-Only Language Modeling

Most GPT-style models use next-token prediction.

Given a token sequence:

```text
tokens = [t0, t1, t2, t3, t4]
```

The model sees:

```text
input  = [t0, t1, t2, t3]
target = [t1, t2, t3, t4]
```

At each position, the model predicts the next token.

```text
position 0: see t0, predict t1
position 1: see t0 t1, predict t2
position 2: see t0 t1 t2, predict t3
position 3: see t0 t1 t2 t3, predict t4
```

This is why causal masks matter. The model must not see future target tokens.

## Training Loop

A training step usually looks like this:

```text
load batch
move tensors to device
forward pass
compute loss
zero old gradients
backward pass
clip gradients if needed
optimizer step
learning-rate schedule step
log metrics
repeat
```

For language modeling:

```text
input_ids: (batch, sequence)
targets:   (batch, sequence)
logits:    (batch, sequence, vocabulary)
loss:      scalar
```

The model produces a vocabulary-sized score vector at every position. The loss
compares each score vector against the correct next token.

## Optimization

Training changes parameters in response to gradients.

Common ingredients:

- AdamW
- learning-rate warmup
- cosine or linear decay
- gradient clipping
- weight decay
- mixed precision
- gradient accumulation

AdamW is common for transformer training because it combines adaptive updates
with decoupled weight decay. Warmup is common because early gradients can be
unstable before activations, optimizer moments, and scale settle into a useful
range.

## Checkpointing

A checkpoint is not just model weights.

A good checkpoint includes:

- model weights
- optimizer state
- scheduler state
- training step
- tokenizer
- model config
- random number generator states
- data-loader or dataset position when resumability matters
- code version or commit hash
- training arguments

A checkpoint is useful only if you can load it and prove that resumed training
continues from the same state.

## Evaluation During Training

Track:

- train loss
- validation loss
- tokens per second
- examples per second
- GPU memory
- gradient norm
- learning rate
- loss scale for mixed precision
- generated samples
- benchmark subsets when appropriate

Generated samples are useful but not enough. Samples are high-variance and easy
to cherry-pick. Validation loss and targeted evals give a steadier signal.

## Scaling

Scaling is not magic. It is optimization under constraints:

- parameters
- training tokens
- data quality
- context length
- batch size
- optimizer memory
- activation memory
- communication overhead
- wall-clock time
- inference cost

The historical scaling-law result from Kaplan et al. showed smooth power-law
relationships between loss and compute, model size, and data size. The later
Chinchilla result argued that many large models were undertrained on too few
tokens for their parameter count, shifting attention toward compute-optimal
data/model tradeoffs.

Practical translation:

```text
Bigger is not automatically better if the data, compute, and training duration
are mismatched.
```

## Research Trail

- "Attention Is All You Need" introduced the Transformer architecture and the
  now-familiar warmup plus decay style of training schedules:
  https://arxiv.org/abs/1706.03762
- "Decoupled Weight Decay Regularization" introduced AdamW-style decoupled
  weight decay:
  https://arxiv.org/abs/1711.05101
- "Scaling Laws for Neural Language Models" studied smooth power-law scaling of
  language model loss with model size, data, and compute:
  https://arxiv.org/abs/2001.08361
- "Training Compute-Optimal Large Language Models" introduced the Chinchilla
  compute-optimal perspective:
  https://arxiv.org/abs/2203.15556
- "Language Models are Few-Shot Learners" showed GPT-3-style scaling and
  in-context learning behavior:
  https://arxiv.org/abs/2005.14165

## Completion Standard

You understand this module when you can:

- write a correct decoder-only training step
- explain target shifting and causal masking
- identify which tensors have which shapes
- estimate optimizer memory
- explain why AdamW stores more than weights
- resume from a checkpoint
- distinguish train loss, validation loss, and sample quality
- design a small scaling experiment
- explain what scaling laws do and do not promise
- diagnose common training failures from logs
