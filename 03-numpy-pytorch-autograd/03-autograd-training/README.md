# 03.3 Autograd and Training

## Purpose

Autograd computes gradients so models can learn.

In Module 2, you manually computed gradients with the chain rule. PyTorch
automates that process. It records the operations used to produce a loss, then
walks backward through those operations to compute gradients.

## Computation Graph

Suppose:

```python
prediction = x * w
loss = (prediction - y).pow(2).mean()
```

The graph is:

```text
x, w -> multiply -> prediction
prediction, y -> subtract -> error
error -> square -> squared_error
squared_error -> mean -> loss
```

When you call:

```python
loss.backward()
```

PyTorch computes:

```text
d loss / d w
d loss / d x if x requires grad
```

The gradient lands in `.grad` fields of leaf tensors that require gradients.

## Leaf Tensors

A leaf tensor is a tensor created directly by the user, not as the result of an
operation.

Model parameters are leaf tensors:

```python
w = torch.nn.Parameter(...)
```

Intermediate activations are usually not leaves:

```python
h = x @ w
```

By default, PyTorch stores gradients for leaf tensors. It does not store `.grad`
for every intermediate unless you ask it to retain them.

## Scalar Loss

The most common backward call assumes a scalar loss:

```python
loss.backward()
```

If the output has multiple values, PyTorch needs to know what upstream gradient
to use. That is why training losses are typically reduced to one scalar with a
mean or sum.

Reduction choice matters:

```text
mean loss: gradient scale is less dependent on batch size
sum loss: gradient scale grows with number of examples/tokens
```

## Gradient Accumulation

Gradients accumulate by default.

Training loop:

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

If you skip `zero_grad`, the new gradients add to the old gradients. That can be
useful for gradient accumulation, but it is a bug if unintended.

## Detach

Detaching a tensor stops gradient flow.

```python
z = y.detach()
```

After this, operations using `z` do not send gradients back through `y`.

This is useful when:

- logging values
- freezing part of a computation
- using target networks
- preventing gradients through generated samples

It is dangerous when accidental. A detached activation can make a model stop
learning while the loss still computes.

## No Grad

Evaluation should usually use:

```python
with torch.no_grad():
    logits = model(x)
```

This prevents graph construction, which saves memory and compute.

Use `no_grad` for:

- validation
- inference
- metric computation
- sample generation when not training through samples

Do not use it around training forward passes.

## In-Place Operations

In-place operations modify a tensor directly:

```python
x.add_(1)
```

They can break autograd if PyTorch needs the original value to compute a
gradient.

Not all in-place operations are bad. The problem is changing a value that the
backward pass expects to still exist.

When debugging strange autograd errors, remove in-place operations first.

## Gradient Debugging

Ask:

- Is the loss connected to parameters?
- Are gradients nonzero?
- Are gradients finite?
- Do parameters change after the optimizer step?
- Is any tensor accidentally detached?
- Is `no_grad` used only during evaluation?
- Is the model in train mode during training?
- Are gradients being cleared intentionally?

Useful checks:

```python
for name, p in model.named_parameters():
    print(name, p.grad is None, p.grad.norm() if p.grad is not None else None)
```

## Tiny Manual Comparison

For:

```text
prediction = w * x
loss = (prediction - target)^2
```

Manual gradient:

```text
d loss / d w = 2 * (prediction - target) * x
```

Compare that to PyTorch:

```python
w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(4.0)
target = torch.tensor(10.0)

loss = (w * x - target).pow(2)
loss.backward()
print(w.grad)
```

If you cannot make this tiny case match, do not trust a larger training loop.

## Common Bugs

- Calling `.detach()` too early.
- Wrapping training forward pass in `no_grad`.
- Forgetting `zero_grad`.
- Calling `backward` twice without retaining the graph.
- In-place operation modifies a needed activation.
- Loss does not depend on model parameters.
- Optimizer receives an empty parameter list.

## Practice

1. Train a one-layer linear model on a tiny dataset and confirm loss decreases.
2. Compare one manual gradient with PyTorch autograd.
3. Intentionally detach the prediction and explain what happens.
4. Intentionally skip `zero_grad` and inspect gradient accumulation.
5. Run validation with and without `no_grad` and compare memory behavior if
   possible.

## Project Checkpoint

Compare one manual gradient with PyTorch autograd on the same tiny example, then
write a short explanation of the computation graph.
