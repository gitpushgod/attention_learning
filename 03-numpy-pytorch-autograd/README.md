# Module 3: NumPy, PyTorch, and Autograd

## Goal

Move from hand-written math to practical tensor programming.

The previous math module explained vectors, matrices, gradients, and loss
functions. This module turns those ideas into code. The goal is not just to know
that `x @ w` is matrix multiplication. The goal is to know what shape it has,
where it lives in memory, whether gradients are tracked, which device runs it,
and how to debug it when it breaks.

Tensor programming is the working language of modern AI engineering.

## Submodules

- [03.1 NumPy Arrays](01-numpy-arrays/README.md)
- [03.2 PyTorch Tensors](02-pytorch-tensors/README.md)
- [03.3 Autograd and Training](03-autograd-training/README.md)
- [03.4 Modules and Optimizers](04-modules-optimizers/README.md)

## The Mental Shift

Beginner Python often looks like this:

```python
out = []
for row in rows:
    value = 0
    for x, w in zip(row, weights):
        value += x * w
    out.append(value)
```

Tensor code expresses the whole operation at once:

```python
out = X @ w
```

This is not only shorter. It changes performance and reasoning:

- operations run in optimized C/CUDA kernels
- shapes become part of the program logic
- broadcasting replaces many explicit loops
- memory layout affects speed
- gradients can be computed automatically

The danger is that tensor code can hide mistakes. A wrong broadcast or wrong
axis can produce a valid-looking result with the wrong meaning.

## NumPy

NumPy teaches array thinking on CPU.

Core ideas:

- shape: how many elements exist along each axis
- dtype: how each element is represented
- strides: how to move through memory
- broadcasting: how smaller arrays expand logically
- vectorization: how to express whole-array operations
- reductions: how axes collapse
- indexing: how views and copies are created

NumPy is excellent for:

- preprocessing
- small experiments
- implementing math from scratch
- testing tensor logic before adding autograd
- understanding broadcasting and shape semantics

## PyTorch

PyTorch tensors look a lot like NumPy arrays, but they add:

- GPU execution
- automatic differentiation
- neural network modules
- optimizers
- mixed precision support
- distributed training support
- compilation and graph capture tools

PyTorch tensor metadata matters:

```text
shape
dtype
device
requires_grad
layout / contiguity
```

Example:

```text
input_ids: (B, T), int64, cpu/cuda, requires_grad=False
x:         (B, T, C), float32/bfloat16, cpu/cuda, requires_grad=True
logits:    (B, T, V), float32/bfloat16, cpu/cuda, requires_grad=True
loss:      scalar, float32, cpu/cuda, requires_grad=True
```

If one of those facts is wrong, training can fail.

## Autograd

Autograd records operations during the forward pass and computes gradients during
the backward pass.

Training loop:

```text
zero gradients
forward pass
compute loss
backward pass
optimizer step
repeat
```

Autograd is not magic. It builds a computation graph. Each operation knows how to
send gradients backward to its inputs. When you call:

```python
loss.backward()
```

PyTorch walks backward through that graph and fills `.grad` fields on leaf
parameters.

## What Can Go Wrong

Common tensor bugs:

- shape mismatch
- silent broadcasting mistake
- wrong dtype for targets
- CPU tensor mixed with CUDA tensor
- detached tensor breaks gradient flow
- in-place operation overwrites needed values
- loss is not connected to model parameters
- gradients accumulate across steps
- evaluation accidentally tracks gradients
- dropout still enabled during validation

Debugging tensor programs means inspecting metadata and testing tiny examples.

## Tensor Debugging Standard

For any serious training script, build a helper like:

```text
name
shape
dtype
device
requires_grad
min / max / mean when useful
contains nan or inf
```

Use it on:

- one input batch
- embeddings
- logits
- targets
- loss
- gradients

The fastest path to fixing tensor bugs is making invisible tensor state visible.

## PyTorch Modules

Common building blocks:

- `nn.Embedding`: token ID lookup table
- `nn.Linear`: matrix multiplication plus bias
- `nn.LayerNorm`: normalize features within a token representation
- `nn.Dropout`: randomly zero activations during training
- `nn.ModuleList`: register a list of submodules
- `nn.CrossEntropyLoss`: stable logits-to-loss function

You should know what each module does mathematically, not just how to call it.

## Research and Documentation Trail

- NumPy documentation on broadcasting:
  https://numpy.org/doc/stable/user/basics.broadcasting.html
- PyTorch autograd mechanics:
  https://pytorch.org/docs/stable/notes/autograd.html
- PyTorch tensor views:
  https://pytorch.org/docs/stable/tensor_view.html
- Automatic differentiation background:
  https://arxiv.org/abs/1502.05767

## Completion Standard

You understand this module when you can:

- implement row-wise softmax in NumPy
- implement attention in NumPy and PyTorch
- explain broadcasting without hand-waving
- inspect shape, dtype, device, and gradient state
- train a tiny PyTorch model
- compare a manual gradient to an autograd gradient
- explain why `zero_grad`, `backward`, and `step` are all needed
- debug a broken training loop from tensor metadata
