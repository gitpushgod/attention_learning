# 03.2 PyTorch Tensors

## Purpose

PyTorch tensors add GPU execution and autograd-ready computation to NumPy-style
array programming.

A tensor is the basic object flowing through a PyTorch model. Inputs, embeddings,
activations, logits, losses, parameters, and gradients are all tensors.

## Tensor Metadata

Always track:

- shape
- dtype
- device
- requires_grad
- layout / contiguity when performance matters

Example:

```text
input_ids:  (B, T), int64, cpu/cuda, requires_grad=False
embeddings: (B, T, C), float32, cpu/cuda, requires_grad=True
logits:     (B, T, V), float32, cpu/cuda, requires_grad=True
targets:    (B, T), int64, cpu/cuda, requires_grad=False
```

This metadata is part of the program. A tensor with the right values but wrong
dtype can still break training.

## Dtype Rules

Common dtypes:

```text
torch.float32: common default for neural network values
torch.float16: lower precision, often used on GPUs
torch.bfloat16: lower precision with wider exponent range
torch.int64: common dtype for token IDs and class targets
torch.bool: masks
```

Examples:

- `nn.Embedding` expects integer token IDs, often `int64`.
- `nn.CrossEntropyLoss` expects logits as floating point and targets as integer
  class IDs.
- attention masks are often boolean or additive floating-point masks.

## Device Rules

Operations usually require tensors to be on the same device.

Common devices:

- CPU: `cpu`
- NVIDIA GPU: `cuda`
- Apple GPU: `mps`

Bug example:

```text
x.device = cuda
w.device = cpu
x @ w -> error
```

Fix:

```python
w = w.to(x.device)
```

Device movement is not free. Moving tensors between CPU and GPU inside the
training loop can destroy performance.

## Creating Tensors

Common constructors:

```python
torch.tensor(...)
torch.zeros(...)
torch.ones(...)
torch.randn(...)
torch.arange(...)
```

Prefer specifying dtype and device when ambiguity would matter:

```python
x = torch.randn(32, 128, dtype=torch.float32, device=device)
```

## Views, Reshape, and Contiguity

PyTorch has views like NumPy.

```python
y = x.view(...)
z = x.reshape(...)
```

`view` requires compatible memory layout. `reshape` may return a view or create a
copy.

After transposes, tensors may be non-contiguous:

```python
y = x.transpose(0, 1)
```

Some operations require contiguous memory or become faster with it:

```python
y = y.contiguous()
```

Do not add `.contiguous()` blindly. Use it when layout actually matters.

## Broadcasting

PyTorch follows NumPy-style broadcasting.

Example:

```text
x:    (B, T, C)
bias: (C)
x + bias -> (B, T, C)
```

This is useful for biases, masks, and normalization. It is also a common source
of silent bugs.

## Masks

Masks usually appear as:

```text
bool mask: True means keep or mask depending on convention
additive mask: 0 for allowed, large negative for blocked
```

Attention code often uses additive masks before softmax:

```python
scores = scores.masked_fill(mask, -torch.inf)
weights = torch.softmax(scores, dim=-1)
```

Always document mask convention. `True means keep` and `True means block` are
both common in different APIs.

## Requires Grad

`requires_grad=True` tells PyTorch to track operations for autograd.

Model parameters usually require gradients:

```python
w = torch.nn.Parameter(torch.randn(128, 64))
```

Input token IDs do not:

```python
input_ids.requires_grad == False
```

Embeddings produced from token IDs can participate in gradients because the
embedding table is a parameter.

## Practical Inspection Helper

Write a helper:

```python
def describe(name, tensor):
    print(name, tensor.shape, tensor.dtype, tensor.device, tensor.requires_grad)
```

Use it often. Most PyTorch bugs are easier when tensor metadata is visible.

## Common Bugs

- CPU/CUDA device mismatch.
- Wrong target dtype for cross-entropy.
- Floating token IDs passed to embedding.
- Silent broadcasting over the wrong axis.
- Calling `.item()` and breaking tensor flow when a tensor is still needed.
- Moving data to GPU one tiny tensor at a time.
- Forgetting that transposed tensors may be non-contiguous.

## Practice

1. Create a tensor and print shape, dtype, device, and requires-grad.
2. Move it to GPU if available.
3. Perform matrix multiplication.
4. Create a `(B, T, C)` tensor and add a `(C,)` bias.
5. Build an additive attention mask.
6. Write a tensor inspection helper.

## Project Checkpoint

Create a tensor inspection helper that prints name, shape, dtype, device,
requires-grad, min, max, and whether the tensor contains `nan` or `inf`.
