# 06.3 Multi-Head Attention and Transformer Blocks

## Purpose

Transformer blocks combine attention, MLPs, normalization, and residual paths. Attention is the most famous part, but a working transformer block is a system of cooperating pieces.

Reference: the original Transformer paper introduced the basic attention-and-feed-forward block structure used as the starting point for later architectures: https://arxiv.org/abs/1706.03762

## From Single-Head to Multi-Head Attention

Single-head attention computes one attention pattern. Multi-head attention computes several attention patterns in parallel.

Why use multiple heads?

Because one attention distribution may not be enough. Different heads can specialize in different relationships:

- previous token
- matching delimiter
- subject-verb relation
- local syntax
- long-range reference
- document boundary
- retrieval-like copying

This specialization is not guaranteed, and heads are not always cleanly interpretable, but the design gives the model multiple independent attention subspaces.

## Shape Setup

Use:

```text
B = batch size
T = sequence length
C = model width / embedding size
H = number of heads
D = per-head dimension
```

Usually:

```text
C = H * D
```

Input:

```text
x: (B, T, C)
```

Linear projections produce:

```text
q: (B, T, C)
k: (B, T, C)
v: (B, T, C)
```

Then reshape into heads:

```text
q: (B, H, T, D)
k: (B, H, T, D)
v: (B, H, T, D)
```

Attention scores:

```text
scores = q @ k.transpose(-2, -1) / sqrt(D)
scores: (B, H, T, T)
```

Attention probabilities:

```text
weights = softmax(scores, dim=-1)
weights: (B, H, T, T)
```

Weighted values:

```text
head_output = weights @ v
head_output: (B, H, T, D)
```

Merge heads:

```text
transpose -> (B, T, H, D)
reshape   -> (B, T, C)
```

Final output projection:

```text
out = merged @ W_o
out: (B, T, C)
```

## Worked Shape Example

Let:

```text
B = 2
T = 5
C = 8
H = 2
D = 4
```

Then:

```text
x:       (2, 5, 8)
q raw:   (2, 5, 8)
k raw:   (2, 5, 8)
v raw:   (2, 5, 8)
q heads: (2, 2, 5, 4)
k heads: (2, 2, 5, 4)
v heads: (2, 2, 5, 4)
scores:  (2, 2, 5, 5)
weights: (2, 2, 5, 5)
heads:   (2, 2, 5, 4)
merged:  (2, 5, 8)
output:  (2, 5, 8)
```

Every transformer implementation should make these shape transitions boring and explicit.

## Why Scale by `sqrt(D)`?

Dot products get larger as the dimension grows. If `q` and `k` have many components, the raw dot products can have large magnitude. Large logits make softmax very sharp, which can lead to small gradients.

Scaling:

```text
scores = q @ k.T / sqrt(D)
```

keeps the score distribution in a healthier range as `D` changes.

## The Transformer Block

A common decoder-style pre-norm block:

```text
x = x + attention(norm_1(x))
x = x + mlp(norm_2(x))
```

Expanded:

```text
input
-> normalization
-> masked multi-head attention
-> residual addition
-> normalization
-> MLP / feed-forward network
-> residual addition
-> output
```

Each component has a role:

- attention mixes information across token positions
- MLP transforms each token's representation independently
- normalization stabilizes activation scale
- residual paths preserve information and improve gradient flow

## Attention Mixes Across Tokens

Attention is the communication step. At a given layer, token position `t` can gather information from other allowed positions.

For a causal decoder:

```text
position t may attend to positions <= t
position t may not attend to positions > t
```

This is how the model builds contextual representations without seeing the future.

## The MLP Mixes Across Features

The MLP does not mix token positions. It is applied independently to each position.

Typical shape:

```text
x:      (B, T, C)
hidden: (B, T, 4C)
out:    (B, T, C)
```

The MLP expands the feature dimension, applies a nonlinearity, and projects back.

Example:

```text
mlp(x) = W_2 activation(W_1 x + b_1) + b_2
```

If attention is communication across tokens, the MLP is per-token computation.

## Residual Connections

Residual connections add a block's output back to its input:

```text
x_next = x + block(x)
```

They help because:

- information can pass through unchanged
- gradients have shorter paths backward
- layers can learn refinements instead of complete replacements
- very deep networks become easier to optimize

Without residual paths, deep transformers are much harder to train.

## Normalization: Pre-Norm and Post-Norm

Post-norm, used in the original Transformer:

```text
x = norm(x + attention(x))
x = norm(x + mlp(x))
```

Pre-norm, common in many modern LLMs:

```text
x = x + attention(norm(x))
x = x + mlp(norm(x))
```

Pre-norm often improves optimization stability for deep transformers because the residual stream has a more direct path.

## Dropout

Some transformer blocks use dropout:

- on attention weights
- after attention output projection
- inside the MLP
- on embeddings

Dropout randomly zeroes activations during training. It can reduce overfitting in smaller-data settings. Many large-scale LLM pretraining runs use little or no dropout because the dataset is enormous and optimization tradeoffs differ.

## Implementation Checklist

For a decoder block, assert:

- `C % H == 0`
- input shape is `(B, T, C)`
- q/k/v head shapes are `(B, H, T, D)`
- attention score shape is `(B, H, T, T)`
- causal mask shape broadcasts correctly
- attention weights sum to 1 over the key dimension
- merged output shape is `(B, T, C)`
- block output shape equals input shape
- no future tokens receive attention

## Common Bugs

### Wrong Transpose

Attention scores need:

```text
q @ k.transpose(-2, -1)
```

If you transpose the wrong axes, the shape may fail or, worse, compute the wrong relationships.

### Non-Contiguous View

After transposing heads, tensors may be non-contiguous. In PyTorch, `view` can fail or behave unexpectedly unless the tensor is contiguous. Use `reshape` or call `.contiguous()` before `view` when appropriate.

### Mask Broadcast Bug

A causal mask might have shape:

```text
(T, T)
```

Scores have shape:

```text
(B, H, T, T)
```

Broadcasting can work, but you must verify it applies across batch and heads as intended.

### Missing Output Projection

Multi-head attention usually concatenates heads and then applies an output projection. Forgetting this projection changes the block's parameterization and may break compatibility with standard architectures.

## Practice

Write the shape of every tensor in a 2-head attention block with:

```text
B = 3
T = 6
C = 8
H = 2
```

Then answer:

- What is `D`?
- What is the shape of `scores`?
- What is the shape of the merged head output?
- Why must `C` be divisible by `H`?
- Which tensor proves that each query position has a distribution over key positions?

## Project Checkpoint

Build one transformer block with shape assertions. Include:

- token input of shape `(B, T, C)`
- pre-norm attention
- causal mask
- multi-head split and merge
- output projection
- MLP
- residual connections
- printed shape table
- test proving future attention is masked
