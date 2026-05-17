# Module 1: Programming, Math, and Measurement

## Submodules

- [01.1 Python Engineering for ML](01-python-engineering/README.md)
- [01.2 Numerical Programming Habits](02-numerical-programming/README.md)
- [01.3 Testing and Debugging Numerical Code](03-testing-debugging/README.md)
- [01.4 Benchmarking and Measurement](04-benchmarking/README.md)

## Goal

Build the programming habits needed for AI systems: clear Python, small tests, numerical checks, timing, and reproducible scripts.

## Core Ideas

AI code is ordinary software plus numerical pressure.

You need to be able to:

- write simple data transformations
- inspect intermediate values
- test edge cases
- time code honestly
- avoid accidental global state
- make experiments reproducible

## Python Foundations

Important Python concepts:

- functions
- lists and dictionaries
- classes when they reduce complexity
- iterators
- file I/O
- command-line arguments
- exceptions
- type hints
- unit tests

## Numerical Programming Habits

When working with numbers:

- test with tiny inputs first
- print intermediate values
- compare against a hand-computed answer
- use tolerances for floating-point comparison
- avoid assuming exact equality for floats

## Measurement

A benchmark should specify:

- hardware
- software versions
- input sizes
- warmup
- number of runs
- what is included in the timed region
- mean, median, and tail behavior when relevant

Bad benchmark:

```text
my code is faster
```

Good benchmark:

```text
batch=16, sequence=512, dtype=float16, A100, 100 warmup steps,
1000 measured steps, median latency 3.8 ms
```

## Testing

Test:

- shapes
- dtypes
- deterministic outputs for small examples
- numerical closeness
- error handling
- boundary cases

Use assertions before building a full test suite.

## First-Principles Measurement Questions

- What exactly am I measuring?
- What work happens before timing starts?
- Is the device synchronized?
- Am I measuring Python overhead, data loading, kernel time, network time, or all of them?
- Is the result reproducible?
