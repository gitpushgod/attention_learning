# 01.1 Python Engineering for ML

## Purpose

Basic Python is assumed, but ML projects require disciplined Python: clear functions, explicit data flow, and reproducible scripts.

## Core Ideas

Write functions that:

- have clear inputs and outputs
- avoid hidden global state
- validate assumptions
- return useful values instead of only printing
- are small enough to test

Use simple structures first:

- lists for tiny numerical examples
- dictionaries for vocabularies and configs
- dataclasses when a config grows
- modules when code needs reuse

## Guidance

Before using a framework, implement the tiny version yourself. This builds a reference for debugging.

Example:

```text
manual dot product -> NumPy dot product -> PyTorch matmul
```

## Practice

Implement:

- `dot(a, b)`
- `transpose(matrix)`
- `matmul(a, b)`
- shape checks for invalid inputs

## Project Checkpoint

Start a tiny linear algebra library that later modules can compare against NumPy and PyTorch.
