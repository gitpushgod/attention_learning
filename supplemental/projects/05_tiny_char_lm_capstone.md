# Project 5: Capstone Tiny Char LM

## Goal

Once the earlier projects feel comfortable, build a very small character-level next-token model in a real deep learning framework such as PyTorch.

This capstone is about seeing how the mechanism is used in a trainable model, which adds:

- datasets
- gradients
- optimization
- batching
- loss functions

That is a bigger step.

## What you should already feel comfortable with

- vectors and dot products
- softmax
- single-query attention
- self-attention over a sequence
- causal masking
- the structure of a transformer block

## Suggested milestones

1. Build a bigram baseline first.
2. Replace or augment it with masked self-attention.
3. Train on a tiny text file.
4. Generate sample text.
5. Inspect attention weights for a few prompts.

## What to observe

- how next-token prediction drives learning
- how training differs from the fixed-weight demos in this repo
- whether attention weights become sharper over time
- what the model remembers poorly even after training

## If this feels too large

Repeat projects `02` through `04` until the data flow feels natural, then return to this capstone.
