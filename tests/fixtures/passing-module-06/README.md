# Passing Module 6 Fixture

This fixture represents a complete-enough Module 6 submission for local grader checks.

## Concept

Attention computes a weighted retrieval over values. A query compares against keys to produce scores, softmax turns those scores into weights, and the weighted sum of values becomes the output.

For causal language modeling, a token may attend only to itself and previous tokens. If it attends to future tokens, training leaks the answer.

## Shapes

```text
x:       (B, T, C)
q/k/v:   (B, H, T, D)
scores:  (B, H, T, T)
weights: (B, H, T, T)
output:  (B, T, C)
```

## Results

The implementation includes shape assertions and a small mask test. The expected local grader evidence score is at least 5/5 because the fixture has readable files, explanation, Python implementation, tests/assertions, and result notes.
