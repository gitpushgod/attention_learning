# Module 6: Attention and Transformers

## Submodules

- [06.1 The Attention Mechanism](01-attention-mechanism/README.md)
- [06.2 Causal Masks and Position Information](02-causal-masks-positions/README.md)
- [06.3 Multi-Head Attention and Transformer Blocks](03-multihead-transformer-blocks/README.md)
- [06.4 Transformer Variants](04-transformer-variants/README.md)

## Goal

Understand transformers from first principles and implement the major pieces.

## Why Attention Exists

Embeddings alone give each token a starting representation.

Attention makes representations context-aware by letting each token read from other tokens.

Core operation:

```text
scores = query @ keys.T
weights = softmax(scores)
output = weights @ values
```

## Query, Key, Value

Mental model:

- query: what this token is looking for
- key: what this token offers for matching
- value: what information this token contributes if selected

The Q/K/V split lets the model learn different spaces for matching and content transfer.

## Causal Masking

Decoder-only language models must not look at future tokens while predicting.

A causal mask blocks attention to future positions.

Without it, training would leak answers.

## Multi-Head Attention

Multiple heads let the model compute multiple attention patterns in parallel.

Shape path:

```text
x:       (B, T, C)
qkv:     (B, T, 3C)
q/k/v:   (B, H, T, D)
scores:  (B, H, T, T)
out:     (B, T, C)
```

## Transformer Block

Common decoder block:

```text
x -> layer norm -> masked multi-head attention -> residual
  -> layer norm -> MLP -> residual
```

The attention mixes across tokens. The MLP transforms per token. The residual path preserves information and helps optimization.

## Positional Information

Attention needs position information.

Important approaches:

- learned absolute embeddings
- sinusoidal encodings
- rotary position embeddings
- relative position bias
- ALiBi-style biases

## Modern Transformer Variants

Study these once the basic block is clear:

- decoder-only LLMs
- encoder-only models
- encoder-decoder models
- mixture-of-experts layers
- grouped-query attention
- multi-query attention
- sliding-window attention
- sparse attention

## Implementation Standard

You should be able to implement:

- single-head attention
- causal mask
- multi-head attention
- layer norm
- MLP
- transformer block
- small decoder-only language model
