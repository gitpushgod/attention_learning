# Module 6 Projects

These projects move from attention as an equation to transformer blocks as runnable systems. The expected output is code plus a written explanation with shapes, masks, and failure cases.

## Project 6.1: Attention From Scratch, Three Ways

Implement attention in:

- pure Python
- NumPy
- PyTorch

Use the same tiny input example for all three.

### Required Features

Include:

- fixed `q`, `k`, and `v` values
- score matrix
- scaled scores
- stable softmax
- attention weights
- final output
- optional causal mask

### Required Comparisons

Show:

- pure Python output
- NumPy output
- PyTorch output
- maximum absolute difference between implementations
- speed comparison on a larger random input

### Required Report

Explain:

- what pure Python reveals
- what NumPy makes easier
- what PyTorch adds for training
- why scaling matters
- why masking matters
- which axis softmax uses and why

## Project 6.2: Tiny Decoder Transformer Block

Build one decoder block.

### Include

- token embeddings
- positional information
- masked multi-head attention
- output projection
- residual paths
- normalization
- MLP
- final shape assertions

### Required Shape Trace

Print or write a table:

```text
tensor | shape | explanation
```

Include:

- token IDs
- token embeddings
- position-enhanced embeddings
- q/k/v before head split
- q/k/v after head split
- attention scores
- attention weights
- attention output per head
- merged attention output
- post-attention residual
- MLP hidden state
- block output

### Required Tests

Test:

- output shape equals input hidden shape
- future tokens are masked
- attention weights sum to 1 over allowed keys
- changing a future token does not change earlier outputs
- changing a past token can change later outputs

### Required Report

Explain the block as:

```text
attention = communication across positions
MLP = per-position computation
residual = preserve and refine state
normalization = stabilize scale
```

## Project 6.3: Mini GPT Forward Pass

Build a tiny decoder-only language model forward pass. It does not need to train well. It must be correct and inspectable.

### Include

- token embedding
- positional method
- at least one transformer block
- final normalization
- language modeling head
- logits over vocabulary

### Shapes

For:

```text
B = 2
T = 8
vocab_size = 32
d_model = 16
```

Report:

```text
input_ids: (2, 8)
hidden:    (2, 8, 16)
logits:    (2, 8, 32)
```

### Next-Token Loss

Create shifted labels and compute cross-entropy loss. Explain:

- which logits predict which labels
- why labels are shifted
- why future masking is required
- why padding labels may need an ignore index

## Project 6.4: Transformer Architecture Report

Pick three real transformer model families.

Compare:

- decoder-only vs encoder-only vs encoder-decoder
- positional method
- attention variant
- normalization
- MLP type
- parameter scale
- intended use
- inference implications

### Required Table

```text
model | family | attention | positions | norm | MLP | best use | serving implication
```

### Required Analysis

Answer:

- Which model naturally supports left-to-right generation?
- Which model is best suited for embeddings or classification?
- Which model is best suited for sequence-to-sequence tasks?
- Which architecture has the most obvious KV cache concern?
- Which design choices are about quality?
- Which design choices are about serving efficiency?

## Project 6.5: Mask Bug Investigation

Create a tiny decoder block and intentionally break the mask.

### Experiments

Run:

1. correct causal mask
2. no mask
3. mask with one future position accidentally allowed
4. mask broadcast over the wrong axis

### Required Checks

For each case, show:

- attention matrix
- whether future positions receive nonzero attention
- whether changing a future token changes earlier outputs
- explanation of why the case is valid or invalid

This project should make causal leakage visible, not just theoretical.
