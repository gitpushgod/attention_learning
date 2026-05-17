# 06.1 The Attention Mechanism

## Purpose

Attention lets each token build a context-aware representation by reading from
other tokens.

An embedding by itself is a token's starting meaning. It does not know how that
token is being used in the current sentence.

Example:

```text
The bat flew out of the cave.
He swung the bat at the ball.
```

The word `bat` starts with one learned representation, but the surrounding words
should change what information the model carries forward. Attention is the
mechanism that lets a token look at the rest of the sequence and decide what is
relevant.

## The Core Operation

Scaled dot-product attention is:

```text
scores = Q @ K.T / sqrt(d_k)
weights = softmax(scores)
output = weights @ V
```

Read it as:

```text
compare queries to keys
turn comparison scores into probabilities
use those probabilities to take weighted averages of values
```

This is the whole mechanism. The rest of the transformer block exists to make
this operation trainable, stable, expressive, and efficient.

## Query, Key, and Value

For each token representation `x`, the model learns three projections:

```text
q = x @ W_q
k = x @ W_k
v = x @ W_v
```

Mental model:

- query: what this token is looking for
- key: what this token advertises for matching
- value: what this token contributes if it is attended to

The split matters because matching and information transfer are different jobs.
A token might be useful to match on syntax but useful to copy semantic content
from a different subspace.

## Single-Query Attention

Start with one query and three key/value pairs.

```text
q  = [1, 0]
k1 = [1, 0]
k2 = [0, 1]
k3 = [1, 1]

v1 = [10, 0]
v2 = [0, 10]
v3 = [10, 10]
```

Compute dot-product scores:

```text
score1 = q dot k1 = 1*1 + 0*0 = 1
score2 = q dot k2 = 1*0 + 0*1 = 0
score3 = q dot k3 = 1*1 + 0*1 = 1
```

So:

```text
scores = [1, 0, 1]
```

Softmax turns scores into weights:

```text
exp(1) ~= 2.718
exp(0) = 1
exp(1) ~= 2.718

sum = 2.718 + 1 + 2.718 = 6.436

weights ~= [0.422, 0.155, 0.422]
```

Now take a weighted average of values:

```text
output = 0.422*v1 + 0.155*v2 + 0.422*v3
```

Coordinate by coordinate:

```text
first coordinate  = 0.422*10 + 0.155*0  + 0.422*10 = 8.44
second coordinate = 0.422*0  + 0.155*10 + 0.422*10 = 5.77
```

So:

```text
output ~= [8.44, 5.77]
```

The output is not one value vector copied exactly. It is a mixture of value
vectors, with larger weights on keys that matched the query.

## Self-Attention

Self-attention means every token creates a query, key, and value from the same
sequence.

For a sequence:

```text
x: (T, C)
```

learned projections create:

```text
Q: (T, D)
K: (T, D)
V: (T, Dv)
```

Then:

```text
scores = Q @ K.T
```

Shapes:

```text
Q:        (T, D)
K.T:      (D, T)
scores:   (T, T)
```

Each row of `scores` belongs to one query position. Each column belongs to one
key position.

```text
scores[i, j] = how much token i attends to token j before softmax
```

Then:

```text
weights = softmax(scores, axis=keys)
output = weights @ V
```

Shapes:

```text
weights: (T, T)
V:       (T, Dv)
output:  (T, Dv)
```

Each output row is a context-aware representation for one token.

## Row-Wise Softmax

Softmax must be applied across keys for each query.

For:

```text
scores: (T_query, T_key)
```

the softmax is:

```text
weights[i, :] = softmax(scores[i, :])
```

Each row sums to 1:

```text
sum_j weights[i, j] = 1
```

This means:

```text
for this query token, distribute attention over available key tokens
```

If you apply softmax over the wrong axis, the model no longer has a valid
per-query distribution over tokens. The code may still run, which makes this bug
dangerous.

## Why Scale by `sqrt(d_k)`

The scaled formula is:

```text
scores = Q @ K.T / sqrt(d_k)
```

Why divide by `sqrt(d_k)`?

If query and key components have roughly zero mean and unit variance, their dot
product adds `d_k` terms:

```text
q dot k = q1*k1 + q2*k2 + ... + qd*kd
```

As `d_k` grows, the dot products tend to have larger variance. Large scores make
softmax very sharp.

Sharp softmax:

```text
scores = [20, 0, -5]
weights ~= [almost 1, almost 0, almost 0]
```

When softmax saturates, gradients can become small for most positions. Scaling
keeps scores in a range where softmax can still express graded preferences.

## Attention Is Content-Based Routing

Attention is often described as "looking at" tokens. A more engineering-minded
description is:

```text
attention routes information from value vectors according to query-key matches
```

The route is soft because multiple tokens can contribute.

This is why attention is useful for:

- resolving pronouns
- copying names
- connecting function calls to definitions
- using earlier facts in a conversation
- matching question words to answer spans
- aggregating evidence from a document

## Attention Weights Are Not Always Explanations

Attention weights are inspectable, but they are not a complete explanation of
model behavior.

Reasons:

- values may encode information that is not human-readable
- multiple heads interact
- later MLPs transform the representation
- residual streams carry information around attention
- similar outputs can arise from different attention patterns

Attention inspection is useful for debugging, but do not treat attention maps as
full causal explanations without additional tests.

## Complexity

Full attention creates a score for every query/key pair.

For sequence length `T`:

```text
scores: (T, T)
```

That is `T^2` scores.

If `T = 1024`:

```text
T^2 = 1,048,576
```

If `T = 8192`:

```text
T^2 = 67,108,864
```

This quadratic scaling is a major reason long-context transformers are
expensive.

## Implementation Sketch

Single-head self-attention:

```python
def attention(x, W_q, W_k, W_v):
    Q = x @ W_q
    K = x @ W_k
    V = x @ W_v

    scores = Q @ K.T / sqrt(Q.shape[-1])
    weights = softmax(scores, axis=-1)
    return weights @ V
```

Important checks:

```text
Q and K must share the same last dimension.
softmax must run over key positions.
weights rows should sum to 1.
output sequence length should match query sequence length.
```

## Numerical Stability

Softmax should be stable:

```text
softmax(scores) = exp(scores - max(scores)) / sum(exp(scores - max(scores)))
```

In attention, do this row by row.

Large scores can saturate attention. Very negative masked scores are used to
force certain weights to zero before softmax.

## Modern Kernel Note: FlashAttention

The mathematical attention operation is:

```text
softmax(Q @ K.T / sqrt(d_k)) @ V
```

Naively, this materializes the full attention matrix in memory. FlashAttention
keeps the exact same result but changes the computation schedule so it reads and
writes less GPU memory. It uses tiling and online softmax ideas to avoid storing
the entire `T x T` matrix at once.

The key lesson:

```text
same math, different memory behavior
```

This is why algorithmic implementation details matter even when the formula is
unchanged.

## Common Bugs

- Softmax over the wrong axis.
- Forgetting the `sqrt(d_k)` scaling.
- Mixing up `K.T` dimensions.
- Applying a causal mask after softmax instead of before softmax.
- Masking with `0` instead of a large negative value before softmax.
- Forgetting that attention weights should sum to 1 over keys.
- Interpreting attention weights as a complete explanation.
- Materializing huge attention matrices without checking memory.

## Research Trail

- "Attention Is All You Need" introduced scaled dot-product attention as the
  central operation of the Transformer:
  https://arxiv.org/abs/1706.03762
- "FlashAttention" showed how to compute exact attention with better IO behavior
  on GPUs:
  https://arxiv.org/abs/2205.14135
- "A Mathematical Framework for Transformer Circuits" is useful for thinking
  about attention heads and residual streams mechanistically:
  https://transformer-circuits.pub/2021/framework/index.html

## Practice

1. Compute attention for one query and three key/value pairs by hand.
2. For `T = 4`, write the shape of `Q`, `K`, `V`, `scores`, `weights`, and
   `output`.
3. Explain why softmax is row-wise.
4. Explain why scaling by `sqrt(d_k)` helps.
5. Implement single-query attention in plain Python.
6. Implement full self-attention and assert that every attention row sums to 1.
7. Create a bug by applying softmax over the wrong axis and explain the result.

## Project Checkpoint

Implement single-query attention in plain Python, then full self-attention. Your
writeup must include a hand-worked numeric example, a shape table, and at least
three debugging assertions.
