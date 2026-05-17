# Module 3 Projects

These projects are meant to make tensors, gradients, and training loops feel concrete. Do not treat them as "write a script and move on" assignments. Each project should include a short report that explains the shapes, the math, the debugging checks, and the mistakes you found while building it.

The goal is to leave this module with the ability to read a deep learning implementation and answer four questions:

1. What are the shapes?
2. What computation is being performed?
3. Which values receive gradients?
4. How do I know the result is correct?

## Project 3.1: NumPy Attention Lab

Implement scaled dot-product attention in NumPy, then compare it to a pure-Python reference implementation.

Attention is a good project because it combines nearly every tensor idea in this module:

- matrix multiplication
- transposes
- broadcasting
- softmax
- numerical stability
- shape assertions
- row-wise probability checks
- careful interpretation of axes

### Core Implementation

Start with one small example:

```text
batch = 1
sequence_length = 3
d_model = 4
```

Create `q`, `k`, and `v` arrays with fixed values, not random values at first. Random inputs are useful later, but fixed values make the computation inspectable.

Implement:

```text
scores = q @ k.T / sqrt(d_model)
weights = softmax(scores, axis=-1)
output = weights @ v
```

Then generalize to batched inputs:

```text
q: (batch, query_positions, d_head)
k: (batch, key_positions, d_head)
v: (batch, key_positions, d_head)

scores:  (batch, query_positions, key_positions)
weights: (batch, query_positions, key_positions)
output:  (batch, query_positions, d_head)
```

### Stable Softmax

Implement softmax as:

```text
shifted = x - max(x, axis=-1, keepdims=True)
exp = np.exp(shifted)
probs = exp / sum(exp, axis=-1, keepdims=True)
```

Explain why subtracting the max does not change the final probabilities. The short version is that softmax is invariant to adding or subtracting the same constant from every logit in a row:

```text
softmax(x_i - c) = exp(x_i - c) / sum_j exp(x_j - c)
                 = exp(x_i) exp(-c) / [exp(-c) sum_j exp(x_j)]
                 = exp(x_i) / sum_j exp(x_j)
```

The factor `exp(-c)` appears in both numerator and denominator, so it cancels.

### Required Checks

Include assertions for:

- `scores.shape`
- `weights.shape`
- `output.shape`
- each attention row sums to approximately `1.0`
- no `NaN` or `inf` values appear
- NumPy implementation matches the pure-Python implementation on a tiny case

### Debugging Experiments

Intentionally introduce these bugs and write what happens:

- Softmax over the wrong axis.
- Forgetting the `1 / sqrt(d_head)` scale.
- Using `k` instead of `k.T` in the unbatched version.
- Removing `keepdims=True` from the softmax denominator.
- Making `v` have a different sequence length than `k`.

For each bug, record:

```text
Symptom:
Root cause:
Fix:
Check that would catch it:
```

### Deliverables

- `attention_numpy.py`
- pure-Python reference implementation
- shape table for every intermediate
- stable softmax explanation
- bug report for at least five intentionally introduced mistakes
- tiny printed example showing scores, weights, and output

## Project 3.2: PyTorch Training Loop From First Principles

Build a small PyTorch training loop for either regression or classification. The point is not to get impressive accuracy. The point is to understand every moving part in a real training loop.

### Suggested Regression Task

Generate synthetic data from:

```text
y = 3x_1 - 2x_2 + 0.5 + noise
```

Train a small `nn.Linear(2, 1)` model to recover the relationship.

Before training, write down what the true weights are. After training, compare the learned weights to the true weights. If the model fails to recover them, investigate:

- learning rate too high or too low
- not enough training steps
- shape mismatch between predictions and targets
- target tensor has wrong dtype
- gradients are accumulating accidentally

### Required Training Loop

Your loop should include:

- model creation
- optimizer creation
- loss function
- forward pass
- loss computation
- `optimizer.zero_grad()`
- `loss.backward()`
- gradient norm logging
- `optimizer.step()`
- validation loop under `torch.no_grad()`

Write a short explanation of why each line exists.

For example:

```text
optimizer.zero_grad()
```

is not a cosmetic line. PyTorch accumulates gradients by default. If you skip it, the gradient from the current batch is added to the gradient from previous batches. That is useful for deliberate gradient accumulation, but wrong for an ordinary minibatch training loop.

### One-Batch Overfit Test

Before training on the full dataset, take one tiny batch and train on only that batch until the loss is very small.

This test answers a crucial debugging question:

```text
Can the model, loss, optimizer, and backward pass fit data at all?
```

If the model cannot overfit one batch, do not move on to the full dataset. Something basic is wrong.

### Deliverables

- training script
- validation loop
- loss curve or logged loss table
- gradient norm table
- one-batch overfit result
- explanation of `zero_grad`, `backward`, `step`, and `no_grad`
- final learned parameters compared with expected parameters

## Project 3.3: Autograd Explorer

Create a script that compares manual gradients with PyTorch autograd for several tiny computations.

Start with a scalar model:

```text
y_hat = w * x + b
loss = (y_hat - y)^2
```

Derive the gradients by hand:

```text
d loss / d y_hat = 2(y_hat - y)
d y_hat / d w = x
d y_hat / d b = 1

d loss / d w = 2(y_hat - y)x
d loss / d b = 2(y_hat - y)
```

Then ask PyTorch for the gradients and show that the values match.

### Required Cases

Include:

- one scalar input
- a batch of inputs where the loss is averaged
- a two-layer linear model
- a case where a tensor is detached
- a case where a computation runs inside `torch.no_grad()`
- a case where gradients accumulate because `zero_grad()` was skipped

### Explain the Computation Graph

For each case, identify:

- leaf tensors
- intermediate tensors
- final scalar loss
- which tensors have `.grad`
- which tensors do not have `.grad`
- why

This project should make one point impossible to miss: autograd does not "know calculus" in a vague way. It records operations, applies local derivative rules, and uses the chain rule backward through the recorded graph.

### Deliverables

- manual gradient derivations
- PyTorch gradient comparisons
- examples showing detach and no-grad behavior
- explanation of leaf tensors
- short section titled "Why my first gradient was wrong"

## Project 3.4: Tensor Debugging Notebook

Build a small debugging notebook or script that demonstrates the tensor mistakes you are most likely to make in real projects.

Include one example for each category:

- shape error
- dtype error
- device error
- broadcasting error
- wrong reduction axis
- loss target shape mismatch
- in-place operation interfering with autograd

For each example, include:

```text
Broken code:
Error message or incorrect behavior:
Explanation:
Fixed code:
Preventive check:
```

### Example: Silent Broadcasting Bug

This bug is dangerous because it may not crash:

```text
prediction: (batch, 1)
target:     (batch,)
```

Some losses may broadcast these into a larger shape than intended. The code runs, but the math is wrong.

The fix is to be explicit:

```text
target = target.view(batch, 1)
```

or to make both tensors consistently one-dimensional:

```text
prediction = prediction.squeeze(-1)
```

Then assert:

```text
assert prediction.shape == target.shape
```

### Deliverables

- one runnable debugging script or notebook
- at least seven bug examples
- one-page tensor debugging checklist
- explanation of which bugs crash and which bugs silently corrupt training

## Project 3.5: Mini MLP With a Real Report

Train a small multilayer perceptron on a toy dataset, then write a report that explains the model like an engineer handing it to another engineer.

Your report should include:

- dataset description
- input and target shapes
- model architecture
- parameter count
- loss function
- optimizer and learning rate
- training curve
- validation curve
- overfit-small-batch result
- failure cases
- next experiments

This project is less about novelty and more about communication. A model you cannot explain is a model you cannot debug.
