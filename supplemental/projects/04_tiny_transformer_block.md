# Project 4: Tiny Transformer Block Demo

## Goal

Understand how one simplified transformer block combines:

- positional information
- masked self-attention
- residual connections
- layer normalization
- an MLP

## File

Use [projects/code/project4_transformer_block_demo.py](code/project4_transformer_block_demo.py).

## Tasks

1. Run the script and locate these printed sections:
   - input with position added
   - attention weights
   - output after attention residual
   - output after MLP residual
2. Explain what changed after the attention step.
3. Explain what changed after the MLP step.
4. Add one assertion in code that every attention row sums to about `1`.
5. Change one positional vector and see how the attention weights change.

## Questions to answer

- Why do we add positional information at all?
- What does the residual connection preserve?
- Why does the MLP operate token-by-token after attention?

## Stretch ideas

1. Change the token order and compare outputs.
2. Change the projection weights to make one head-like pattern sharper.
3. Remove the residual additions and inspect how different the outputs become.
