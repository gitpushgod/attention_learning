# Exercise 4: Masks and Transformer Reasoning

Answer each section by writing and running code, then summarize what the output shows.

## Part A: causal masking

1. In a 4-token sequence, which positions can token `3` attend to in a causal language model?
2. Why must token `2` be blocked from attending to token `4` during training?
3. What happens to masked positions before softmax?

## Part B: multi-head attention

4. Why might multiple heads be better than a single head?
5. Does each head need to learn the same pattern? Why or why not?

## Part C: transformer block

6. Put these in order:

- residual add
- attention
- layer norm
- MLP

Use the simplified pre-layer-norm pattern from lesson `05`.

7. What does the MLP do that attention does not?
8. What is the purpose of a residual connection?

## Part D: synthesis

9. Explain the full sentence below in your own words:

"A transformer block uses masked self-attention to mix information across tokens, then uses an MLP to transform each token, while residual paths preserve and refine the running representation."

## Part E: coding

Use [exercises/code/04_causal_mask_starter.py](code/04_causal_mask_starter.py).

10. Implement `apply_causal_mask`.
11. Implement row-wise softmax.
12. Verify that blocked future positions end up with attention weights near zero.
13. Explain why the first row can only attend to itself.
14. Compare your output to [projects/code/project3_causal_attention.py](../projects/code/project3_causal_attention.py) after your starter file works.

Check [exercises/self_check.md](self_check.md) after finishing.
