# 07.3 Optimization and Checkpointing

## Purpose

Training quality depends on optimizer settings, schedules, precision, and
recoverability.

The training loop computes gradients. The optimizer decides how to use those
gradients. The checkpoint system decides whether a long run can survive
interruptions and be reproduced later.

If either is weak, the model may fail for reasons that have nothing to do with
architecture.

## SGD, Adam, and AdamW

Stochastic gradient descent updates parameters using the current gradient:

```text
parameter = parameter - learning_rate * gradient
```

Adam keeps moving averages:

```text
m = moving average of gradients
v = moving average of squared gradients
```

This lets Adam adapt update sizes per parameter.

AdamW adds decoupled weight decay. Instead of mixing weight decay into the
gradient in a way that interacts poorly with Adam's adaptive updates, AdamW
applies weight decay separately.

This is why AdamW is a common default for transformer training.

## Learning Rate

The learning rate controls update size.

Too small:

```text
loss decreases very slowly
training appears stuck
```

Too large:

```text
loss spikes
loss becomes nan
model diverges
```

The correct learning rate depends on model size, batch size, optimizer, schedule,
precision, and data.

## Warmup

Warmup gradually increases learning rate at the start of training.

Example:

```text
step 0:      lr = 0
step 1000:   lr = 25% of max
step 2000:   lr = 50% of max
step 4000:   lr = max
```

Why it helps:

- optimizer moment estimates start from zero
- activations and gradients may be unstable early
- large early updates can damage a randomly initialized model

Warmup does not fix every problem, but it often prevents early divergence.

## Decay

After warmup, learning rate usually decays.

Common schedules:

- cosine decay
- linear decay
- inverse square root decay
- constant with late decay

The intuition:

```text
early training: take larger steps to learn broad structure
late training: take smaller steps to refine
```

## Gradient Clipping

Gradient clipping limits update size when gradients become too large.

Global norm clipping:

```text
if norm(all_gradients) > threshold:
    scale all gradients down
```

This does not make a bad training setup good, but it can prevent one unstable
batch from destroying the run.

## Gradient Accumulation

If the desired batch does not fit in memory, accumulate gradients over smaller
microbatches:

```text
for microbatch in accumulation_steps:
    loss = model(microbatch) / accumulation_steps
    loss.backward()
optimizer.step()
```

This simulates a larger batch, but it is not always identical to true large-batch
training because of details like dropout, normalization, and distributed
synchronization.

## Mixed Precision

Mixed precision uses lower-precision formats to reduce memory and improve
throughput.

Common formats:

```text
FP32: 4 bytes per value
FP16: 2 bytes per value
BF16: 2 bytes per value with wider exponent range than FP16
```

BF16 is often easier to train with than FP16 because it has more exponent range.
FP16 may require loss scaling to avoid gradient underflow.

Always evaluate stability, not just speed.

## Optimizer Memory

Memory is not only model weights.

For AdamW training, a rough parameter-state estimate:

```text
weights
gradients
first moment
second moment
possibly master FP32 weights
```

Example for 100 million parameters:

```text
FP16 weights:        100M * 2 bytes = 200 MB
FP16 gradients:      100M * 2 bytes = 200 MB
FP32 Adam m:         100M * 4 bytes = 400 MB
FP32 Adam v:         100M * 4 bytes = 400 MB
FP32 master weights: 100M * 4 bytes = 400 MB
```

Total before activations:

```text
~1.6 GB
```

Activations, temporary buffers, fragmentation, and distributed overhead can add
much more.

## Checkpoints

Save:

- model weights
- optimizer state
- scheduler state
- step number
- tokenizer/config
- random seed metadata
- training arguments
- code version
- dataset version

A checkpoint is useful only if you can:

```text
load it
resume training
evaluate it
identify what data/code created it
```

## Resume Test

Always test resume logic early.

Procedure:

```text
train 5 steps
save checkpoint
continue 5 more steps
load checkpoint
continue 5 steps
compare metrics and sample behavior
```

Exact equality may be difficult with nondeterministic kernels, but the resumed
run should be sane and continuous.

## Failure Signs

- loss is `nan`
- loss does not move
- validation worsens quickly
- gradients explode
- samples are unchanged
- learning rate is zero when it should not be
- parameters do not change after optimizer step
- checkpoint loads but optimizer state is reset accidentally

## Research Trail

- Adam: https://arxiv.org/abs/1412.6980
- AdamW / decoupled weight decay: https://arxiv.org/abs/1711.05101
- Transformer training schedule in "Attention Is All You Need":
  https://arxiv.org/abs/1706.03762
- Mixed precision training: https://arxiv.org/abs/1710.03740

## Practice

1. Estimate memory for weights, gradients, and AdamW state for 100 million
   parameters.
2. Explain why optimizer state can dominate memory.
3. Sketch a warmup plus cosine decay schedule.
4. Explain what gradient clipping changes and what it does not change.
5. Write a checkpoint dictionary for a tiny training run.

## Project Checkpoint

Add save/load checkpoint support to your training script. Prove that you can
resume training and continue logging from the correct step.
