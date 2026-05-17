# Exercise 3: Attention Step in Code

Complete each step in code and print intermediate values (`scores`, `weights`, and `output`).

Use the toy attention setup below.

- query `q = [2, 1]`
- keys:
  - `k1 = [2, 1]`
  - `k2 = [1, 0]`
  - `k3 = [0, 2]`
- values:
  - `v1 = [10, 0]`
  - `v2 = [0, 10]`
  - `v3 = [5, 5]`

## Part A: scoring

1. Compute the three dot-product scores `q · k1`, `q · k2`, and `q · k3`.
2. Rank the keys from most relevant to least relevant.

## Part B: approximate weighting

Assume softmax on scores `[5, 2, 2]` gives approximate weights:

- `[0.91, 0.045, 0.045]`

3. Using those weights, compute the attention output:

- `0.91 * v1 + 0.045 * v2 + 0.045 * v3`

4. Why is the output much closer to `v1` than to the other values?

## Part C: interpretation

5. If you changed `k3` to `[2, 1]`, what would happen to its score?
6. If two scores are equal, what does that tell you about their relative influence after softmax?
7. In your own words, explain why attention output is a weighted average rather than a hard lookup.

## Part D: coding

Use [exercises/code/03_attention_step_starter.py](code/03_attention_step_starter.py).

8. Implement `dot`.
9. Implement `softmax`.
10. Implement `weighted_sum`.
11. Implement `single_query_attention`.
12. Run the file and compare the printed output to your computed values above.
13. Change the query and predict how the output should move before rerunning.

Check [exercises/self_check.md](self_check.md) after finishing.
