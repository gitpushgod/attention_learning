# 07.1 Training Loop

## Purpose

Training is a repeated process of prediction, loss calculation, gradient
computation, and parameter update.

That sounds simple, but most training bugs live in the details:

- the input and target may be shifted incorrectly
- loss may include padding tokens
- old gradients may accidentally accumulate
- the model may be in eval mode during training
- the optimizer may not step
- gradients may be zero, exploding, or detached
- validation may accidentally update model state

The training loop is the heartbeat of model development. If it is wrong,
everything built on top of it is unreliable.

## One Training Step

A minimal PyTorch-style training step:

```text
model.train()
input_ids, targets = batch
logits = model(input_ids)
loss = cross_entropy(logits, targets)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

A production-quality step usually adds:

```text
move batch to device
mixed precision context
gradient scaling if needed
gradient clipping
learning-rate scheduler
distributed synchronization
logging
error checks
```

## Tensor Shapes

For decoder-only language modeling:

```text
input_ids: (B, T)
targets:   (B, T)
logits:    (B, T, V)
loss:      scalar
```

Where:

```text
B = batch size
T = sequence length
V = vocabulary size
```

Example:

```text
B = 4
T = 8
V = 50,000
```

Then:

```text
input_ids: (4, 8)
targets:   (4, 8)
logits:    (4, 8, 50000)
```

Each of the 32 positions has a 50,000-way classification problem.

## Language Modeling Shift

Given:

```text
tokens = [10, 20, 30, 40, 50]
```

Use:

```text
input  = [10, 20, 30, 40]
target = [20, 30, 40, 50]
```

The model predicts the next token.

```text
input position 0 sees 10 -> target is 20
input position 1 sees 20 -> target is 30
input position 2 sees 30 -> target is 40
input position 3 sees 40 -> target is 50
```

If you forget this shift, the model may learn to copy the current token instead
of predicting the next token.

## Causal Mask

A decoder-only model must not see future tokens.

At position 2:

```text
allowed context: positions 0, 1, 2
blocked context: positions 3, 4, ...
```

Without a causal mask, training becomes easier in the wrong way: the model can
peek at the answer. Validation loss may look good, but generation will fail
because future tokens are not available at inference time.

## Cross-Entropy Loss

The model outputs logits:

```text
logits[b, t, :] = score for every vocabulary token at batch item b and position t
```

The target is one integer token ID:

```text
targets[b, t] = correct next token ID
```

Cross-entropy asks:

```text
How much probability did the model assign to the correct token?
```

If the correct token gets high probability, loss is low. If it gets low
probability, loss is high.

## Flattening for Loss

Many frameworks expect classification logits as:

```text
(N, classes)
```

Language-model logits are:

```text
(B, T, V)
```

So training often reshapes:

```text
logits_flat:  (B*T, V)
targets_flat: (B*T)
```

This treats every token position as a training example.

## Padding Tokens

If sequences have padding:

```text
tokens = [real, real, real, pad, pad]
```

Do not train the model to predict padding unless that is intended.

Common fix:

```text
targets at padding positions = ignore_index
```

Then cross-entropy skips those positions.

Padding bugs are common because the loss still produces a number. You must check
which tokens contributed to it.

## Gradient Lifecycle

Gradients accumulate by default in PyTorch.

This is why the loop includes:

```text
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Meaning:

```text
zero_grad: remove old gradient buffers
backward: compute new gradients
step: update parameters using gradients
```

If you forget `zero_grad`, gradients from multiple steps add together. If you
forget `step`, parameters never change. If you call `backward` on a detached
loss, gradients do not flow.

## Train Mode vs Eval Mode

Training mode:

```text
model.train()
```

Eval mode:

```text
model.eval()
```

This matters for modules like dropout and batch normalization. Transformers often
use dropout during training and disable it during evaluation.

Validation should usually use:

```text
model.eval()
no_grad()
```

This prevents gradient tracking and makes evaluation cheaper and more stable.

## What to Log

At minimum:

- training loss
- validation loss
- learning rate
- gradient norm
- tokens per second
- step number
- batch size
- sequence length

Useful debugging logs:

- max logit
- min logit
- parameter norm
- number of tokens contributing to loss
- sample generation
- GPU memory

## Tiny Overfit Test

Before training on a real dataset, overfit one tiny batch.

Expected behavior:

```text
loss should fall close to zero
samples should memorize the tiny data
```

If the model cannot overfit a tiny batch, suspect:

- target shift bug
- mask bug
- loss shape bug
- optimizer bug
- learning rate problem
- gradients not flowing

This test is one of the fastest ways to validate a training loop.

## Debugging Checklist

Check:

- input shape
- target shape
- target shift
- causal mask
- loss over padding
- train/eval mode
- gradient norms
- parameter updates
- learning rate
- validation under `no_grad`
- whether loss decreases on one batch

## Practice

1. Write pseudocode for one training step and identify every tensor shape.
2. Given token IDs `[5, 8, 9, 2]`, write the input and target for next-token
   prediction.
3. Explain why validation loss should be computed without gradient tracking.
4. Explain what happens if the model sees future tokens during training.
5. Describe a tiny overfit test and what failure would tell you.

## Project Checkpoint

Train a tiny character model until it overfits a short string. Include loss
curve, generated samples, and the exact input-target shifting code.
