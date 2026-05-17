# 01.2 Numerical Programming Habits

## Purpose

ML code is numerical code. Small numerical mistakes can become training failures.

## Core Ideas

Use small examples:

- one vector
- one matrix
- one batch
- one training example

Check:

- shape
- dtype
- value range
- row sums
- expected signs
- known tiny outputs

## Floating Point

Floating-point values are approximate. Avoid exact equality for floats.

Use tolerance checks:

```python
abs(actual - expected) < 1e-6
```

For vectors, compare every element or use a library helper once available.

## Numerical Stability

Stable softmax subtracts the max score before exponentiating.

This prevents overflow while preserving the result.

## Practice

1. Compare `0.1 + 0.2` with `0.3`.
2. Implement `allclose`.
3. Implement naive softmax.
4. Implement stable softmax.
5. Compare both on large scores.

## Project Checkpoint

Add stable softmax and tolerance-based tests to your tiny linear algebra library.
