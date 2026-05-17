# Project 3: Causal Self-Attention Explorer

## Goal

See how self-attention works over a full sequence and how a causal mask blocks future tokens.

## File

Use [projects/code/project3_causal_attention.py](code/project3_causal_attention.py).

## What the script shows

- token embeddings
- learned query, key, and value projections
- raw score matrix
- masked score matrix
- row-wise attention weights
- output vectors for every token

## Tasks

1. Run the script once and scan the printed matrices.
2. Verify that row `1` only attends to token `1`.
3. Verify that row `2` can attend to tokens `1` and `2`, but not later tokens.
4. Add a short check in code that each attention row sums to about `1`.
5. Pick one row and explain what its weights mean in plain English.

## Questions to answer

- Why is the mask applied before softmax instead of after?
- Why does each row sum to `1` after softmax?
- What changes when you alter the embeddings or the projection matrices?

## Stretch ideas

1. Remove the mask and compare the weights.
2. Change one token embedding and see which rows move most.
3. Make the projections identity matrices and see what becomes easier to interpret.
