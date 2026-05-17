# Project 6: NumPy Attention Kernel

## Goal

Rebuild attention using NumPy and compare it against the earlier pure-Python implementation.

## Tasks

1. Implement stable row-wise softmax.
2. Implement `scores = q @ k.T / sqrt(d)`.
3. Add optional causal masking.
4. Compute `weights @ v`.
5. Add shape assertions.
6. Compare output against the pure-Python version.
7. Benchmark both versions on several sequence lengths.

## Deliverables

- working NumPy implementation
- correctness comparison
- shape table
- benchmark table
- short explanation of vectorization

See also [06-attention-transformers/projects.md](../../06-attention-transformers/projects.md).
