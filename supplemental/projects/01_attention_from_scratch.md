# Project 1: Attention from Scratch in Code

## Goal

Implement single-query attention from scratch in plain Python.

## Time

About `45` to `75` minutes.

## Files

- Starter: [projects/code/project1_attention_from_scratch_starter.py](code/project1_attention_from_scratch_starter.py)
- Reference: [projects/code/project2_single_head_attention.py](code/project2_single_head_attention.py)

## Setup

Use this toy problem:

- query `q = [2, 1]`
- keys:
  - `k1 = [2, 1]`
  - `k2 = [1, 0]`
  - `k3 = [0, 2]`
- values:
  - `v1 = [10, 0]`
  - `v2 = [0, 10]`
  - `v3 = [5, 5]`

## Tasks

1. Implement `dot`.
2. Implement `softmax` using a numerically stable shift (`x - max(x)`).
3. Implement `weighted_sum`.
4. Implement `single_query_attention`.
5. Run the starter and verify the output is close to `[9.3208, 0.6792]`.

## Deliverables

- A working starter file with all TODOs completed
- Console output showing the final attention vector
- One short code comment explaining why `softmax` is applied before `weighted_sum`

## Stretch tasks

1. Change the query to `[0, 2]` and rerun.
2. Add a fourth key/value pair and inspect how weights redistribute.
3. Make two scores equal and verify their softmax weights are equal.

If this project feels easy, move to [projects/02_build_attention_in_python.md](02_build_attention_in_python.md).
