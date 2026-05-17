# Exercise 5: NumPy, PyTorch, and Shape Discipline

Answer each section by writing notes, running code, and checking tensor shapes.

## Part A: shapes

1. If `x` has shape `(4, 8)` and `w` has shape `(8, 3)`, what is the shape of `x @ w`?
2. If `tokens` has shape `(batch=2, sequence=5)` and an embedding table has shape `(vocab=100, d_model=16)`, what is the embedding output shape?
3. If `q`, `k`, and `v` have shape `(B, H, T, D)`, what is the attention score shape?
4. Why does attention divide scores by `sqrt(D)`?

## Part B: broadcasting

5. If `x` has shape `(3, 4)` and `bias` has shape `(4,)`, what does `x + bias` do?
6. Give one example where broadcasting could silently produce a wrong result.
7. Why should you use shape assertions while learning?

## Part C: NumPy implementation

Use [exercises/code/05_numpy_tensor_ops_starter.py](code/05_numpy_tensor_ops_starter.py).

8. Implement `stable_softmax`.
9. Implement `numpy_attention`.
10. Add shape assertions for `q`, `k`, `v`, scores, and output.
11. Compare your NumPy output shape with the earlier plain-Python attention code.

## Part D: PyTorch implementation

12. Convert the NumPy example into PyTorch tensors.
13. Run the same attention calculation with `torch.matmul`.
14. Move the tensors to GPU if one is available.
15. Print dtype, device, and shape for every major tensor.

## Part E: reflection

16. What did NumPy make easier than plain Python?
17. What did PyTorch add beyond NumPy?
18. Which bug would be easier to catch with explicit shape assertions?

Check [exercises/self_check.md](self_check.md) after finishing.
