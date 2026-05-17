# Module 3 Exercises

For every coding exercise, print the relevant tensor metadata: shape, dtype,
device when applicable, and whether gradients are tracked.

## NumPy

1. Create a `(2, 3)` array and print shape, dtype, strides, ndim, and size.
2. Estimate its memory usage from element count and dtype.
3. Add a `(3,)` bias vector to it and explain the broadcast.
4. Add a `(2, 1)` column vector to it and explain the broadcast.
5. Try to add a `(2,)` vector to it. Read the error and explain why it fails.
6. Matrix multiply `(4, 8)` by `(8, 16)` and write the output shape before
   running the code.
7. Implement stable row-wise softmax.
8. Prove every softmax row sums to 1.
9. Implement single-head attention in NumPy.
10. Add assertions for `q`, `k`, `v`, scores, weights, and output shapes.

## PyTorch

1. Recreate the same arrays as PyTorch tensors.
2. Print shape, dtype, device, and requires-grad.
3. Move tensors to GPU if available.
4. Intentionally create a CPU/GPU mismatch if you have a GPU, then fix it.
5. Build a tiny `nn.Linear` model.
6. Run a forward pass.
7. Compute a scalar loss.
8. Call `backward`.
9. Print parameter gradients and gradient norms.
10. Confirm at least one parameter changes after `optimizer.step()`.

## Autograd Reasoning

1. Draw the graph PyTorch builds for:

```python
loss = ((x * w) - y).pow(2).mean()
```

2. Compute the manual gradient for the same expression with one scalar example.
3. Compare the manual gradient to PyTorch's gradient.
4. Explain why `with torch.no_grad()` is used during evaluation.
5. Explain why in-place operations can sometimes break gradient computation.
6. Explain what happens if a tensor is detached.
7. Intentionally detach the prediction before computing loss and inspect
   gradients.

## Shape and Dtype Debugging

1. Intentionally create a bad matrix multiply and read the error.
2. Fix the shape.
3. Intentionally pass floating-point targets to cross-entropy and read the error.
4. Fix the dtype.
5. Apply softmax over the wrong dimension and explain why the output is
   semantically wrong even if the code runs.
6. Create a tensor inspection helper and use it on every tensor in a tiny
   training step.

## Module and Optimizer Checks

1. Build a model with `nn.Embedding`, `nn.Linear`, and `nn.LayerNorm`.
2. Print `named_parameters`.
3. Count trainable parameters.
4. Save a checkpoint with model, optimizer, step, and config.
5. Reload the checkpoint.
6. Verify the model produces the same output after reload on a fixed input.
