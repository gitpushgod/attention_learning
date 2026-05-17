# Project 2: Build Attention in Python

## Goal

Inspect a single-query attention calculation in code and then re-implement the helper functions yourself from memory.

## File

Start with [projects/code/project2_single_head_attention.py](code/project2_single_head_attention.py).

## What the script does

It demonstrates:

- dot products
- softmax
- weighted sums
- a final attention output from one query over several keys and values

## Tasks

1. Run the script and inspect scores, weights, and output.
2. Create a new file `projects/code/project2_rebuild.py`.
3. Re-implement `dot`, `softmax`, and `weighted_sum` from scratch.
4. Recreate the same final output vector.
5. Change the query vector and confirm the output moves toward a different value vector.

## Implementation challenge

Add two programmatic checks:

1. A check that softmax weights sum to about `1.0`.
2. A check that output vector length equals value-vector length.

## Questions to answer

- Why does the output move toward the highest-weight value vector?
- What happens if one score becomes much larger than the others?
- Why is softmax better than picking the maximum score directly?

## Stretch ideas

- Add a fourth memory item
- Make two scores equal and inspect the weights
- Replace the values with 3D vectors
