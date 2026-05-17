# Exercise 1: Math and Vectors in Code

Complete each part directly in code, then compare your output with the self-check notes.

## Part A: basic operations

1. Compute `[2, 3] + [4, -1]`.
2. Compute `2 * [3, -2, 1]`.
3. Compute the weighted average `0.6 * [1, 0] + 0.4 * [0, 1]`.

## Part B: dot products

4. Compute `[1, 2] · [3, 4]`.
5. Compute `[2, -1, 3] · [1, 5, 0]`.
6. Which pair is more aligned with `q = [2, 1]`: `k1 = [2, 1]` or `k2 = [0, 2]`? Prove it with a dot product.

## Part C: softmax intuition

7. If the raw scores are `[5, 1, 1]`, which position should get the largest softmax weight?
8. If the raw scores are `[2, 2, 2]`, what should the softmax distribution look like?
9. Why is softmax useful for attention instead of using raw scores directly?

## Part D: connect to attention

10. In one sentence each, explain:

- what a query does
- what a key does
- what a value does

## Part E: coding

Use [exercises/code/01_vector_basics_starter.py](code/01_vector_basics_starter.py).

11. Implement `vector_add`.
12. Implement `scalar_multiply`.
13. Implement `dot`.
14. Run the file and verify that the printed results match your answers from Parts A and B.
15. Change one test case and predict the new output before rerunning.

Check your work with [exercises/self_check.md](self_check.md) when you are done.
