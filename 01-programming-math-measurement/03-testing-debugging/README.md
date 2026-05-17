# 01.3 Testing and Debugging Numerical Code

## Purpose

Testing in ML is not only about application logic. It is also about protecting shapes, numerical behavior, and data assumptions.

## What to Test

Test:

- shape compatibility
- dtype assumptions
- deterministic outputs for tiny examples
- numerical closeness
- invalid inputs
- parsing behavior
- encode/decode round trips

## Debugging Strategy

When a model fails, first shrink the problem.

Use:

- one example
- one batch
- one layer
- one forward pass
- one optimizer step

If a tiny case does not work, a large run will not clarify it.

## Common ML Bugs

- wrong axis
- wrong target shift
- silently broadcasted tensor
- loss over padding
- dtype mismatch
- CPU/GPU device mismatch
- stale gradients

## Practice

Write tests for `dot`, `matmul`, and `softmax`. Include one test that should fail with invalid shapes.

## Project Checkpoint

Create a `tests/` file or script that runs all checks for your tiny math library.
