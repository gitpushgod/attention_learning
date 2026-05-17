# 03.1 NumPy Arrays

## Purpose

NumPy is the bridge between manual loops and tensor programming.

It gives you a clean place to learn the shape and broadcasting habits that later
show up in PyTorch, JAX, TensorFlow, and GPU kernels. If you can reason about a
NumPy array, you can reason about most tensor code.

## What an Array Is

A NumPy array is not just a nested list. It is a typed block of memory plus
metadata.

Important metadata:

- shape: number of elements along each axis
- dtype: type and size of each element
- strides: how many bytes to jump to move along each axis
- ndim: number of axes
- size: total number of elements

Example:

```text
x = [[1, 2, 3],
     [4, 5, 6]]

shape = (2, 3)
ndim = 2
size = 6
```

The shape tells you how to interpret the memory.

## Dtype

The dtype controls numerical behavior and memory use.

Common dtypes:

```text
int64
float64
float32
bool
```

Memory estimate:

```text
elements * bytes_per_element
```

For a `float32` array with shape `(1000, 1000)`:

```text
1,000,000 elements * 4 bytes = 4 MB
```

This habit becomes essential when you later estimate model and activation memory.

## Strides and Views

Strides describe how an array walks through memory.

A transpose may not copy data. It can create a new view with different strides.

```python
x = np.arange(6).reshape(2, 3)
y = x.T
```

`y` may point to the same underlying data as `x`, but interpret it differently.

This matters because:

- views can be cheap
- copies can be expensive
- changing a view may change the original
- non-contiguous layouts can affect performance

## Vectorization

Vectorization means expressing operations over whole arrays instead of Python
loops.

Loop style:

```python
out = []
for value in values:
    out.append(value * 2)
```

Vectorized style:

```python
out = values * 2
```

The vectorized version lets NumPy call optimized low-level code. It is usually
faster and closer to how deep learning code is written.

## Broadcasting

Broadcasting lets arrays with compatible shapes interact.

Example:

```text
x:    (batch, features)
bias: (features,)
x + bias -> (batch, features)
```

If:

```text
x = [[1, 2, 3],
     [4, 5, 6]]

bias = [10, 20, 30]
```

Then:

```text
x + bias = [[11, 22, 33],
            [14, 25, 36]]
```

The bias is logically added to each row.

Broadcasting rule, from the trailing dimensions:

```text
dimensions are compatible if they are equal or one of them is 1
```

Example:

```text
(4, 3) + (3,)    -> valid
(4, 3) + (1, 3)  -> valid
(4, 3) + (4, 1)  -> valid
(4, 3) + (4,)    -> invalid
```

Broadcasting is powerful, but it can hide axis mistakes. Always write shapes.

## Reductions

Reductions collapse axes.

```python
x.sum(axis=0)
x.mean(axis=1)
x.max(axis=-1)
```

For:

```text
x: (batch, features)
```

Then:

```text
x.mean(axis=0): (features)
x.mean(axis=1): (batch)
x.mean():       scalar
```

Axis choice changes meaning. Reducing over batch is not the same as reducing
over features.

## Row-Wise Softmax

Softmax for a matrix of scores usually runs over the last axis.

```text
scores: (rows, classes)
probabilities: (rows, classes)
```

Stable row-wise softmax:

```python
shifted = scores - scores.max(axis=-1, keepdims=True)
exp = np.exp(shifted)
probs = exp / exp.sum(axis=-1, keepdims=True)
```

`keepdims=True` keeps the reduced axis as length 1, which makes broadcasting
clear.

## Attention in NumPy

Single-head attention:

```python
scores = q @ k.T / np.sqrt(q.shape[-1])
weights = softmax(scores)
out = weights @ v
```

Shapes:

```text
q:       (T, D)
k:       (T, D)
v:       (T, Dv)
scores:  (T, T)
weights: (T, T)
out:     (T, Dv)
```

This is a good NumPy capstone because it uses matrix multiplication, transpose,
softmax, broadcasting, and shape discipline.

## Common Bugs

- Using `axis=0` when you meant `axis=-1`.
- Accidentally broadcasting over batch.
- Assuming transpose copied data.
- Mixing integer arrays with operations that require float division.
- Computing naive softmax without subtracting the max.
- Forgetting that `@` means matrix multiplication, not elementwise multiply.

## Practice

1. Create a `(2, 3)` array and print shape, dtype, strides, ndim, and size.
2. Add a `(3,)` bias vector to it and explain the broadcast.
3. Add a `(2, 1)` column vector to it and explain the broadcast.
4. Implement stable row-wise softmax.
5. Implement single-head attention.
6. Add assertions for every shape.

## Project Checkpoint

Rebuild attention in NumPy with shape assertions and compare its output to a
plain-Python implementation on the same tiny input.
