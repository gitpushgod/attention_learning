# 06.2 Causal Masks and Position Information

## Purpose

Language models must know order and must not use future tokens while training.

Attention by itself compares tokens as a set. Without positional information, a
sequence has no built-in order. Without a causal mask, a decoder-only model can
peek at the answers it is supposed to predict.

These two details are easy to treat as implementation chores. They are not. They
define what information the model is allowed to use.

## Causal Masking

For next-token prediction, position `t` may attend only to positions `<= t`.

For sequence length `5`, a causal allow-mask looks like:

```text
row = query position
col = key position

      k0 k1 k2 k3 k4
q0    1  0  0  0  0
q1    1  1  0  0  0
q2    1  1  1  0  0
q3    1  1  1  1  0
q4    1  1  1  1  1
```

Meaning:

```text
q0 can attend to k0
q1 can attend to k0, k1
q2 can attend to k0, k1, k2
...
```

The model is allowed to use the current token and previous tokens. It is not
allowed to use future tokens.

## Mask Before Softmax

Attention scores are masked before softmax.

Unmasked scores:

```text
scores = [2, 5, 1]
```

Suppose the third position is illegal. Use a very negative number:

```text
masked_scores = [2, 5, -inf]
```

Then:

```text
softmax(masked_scores) = [0.047, 0.953, 0.000]
```

If you mask after softmax, the remaining weights may no longer sum to 1 unless
you renormalize. More importantly, the illegal position already influenced the
normalization denominator.

Correct habit:

```text
scores -> add mask -> softmax -> weights
```

## What Goes Wrong Without a Mask

Training target:

```text
input:  [t0, t1, t2]
target: [t1, t2, t3]
```

At position 1, the model should predict `t2` using:

```text
t0, t1
```

Without a causal mask, position 1 can attend to position 2, which contains `t2`
in the input window. That leaks the answer.

Symptom:

```text
training and validation loss may look unusually good
generation quality may still be poor
```

The model learned a cheating path that does not exist at generation time.

## Padding Masks

Causal masks block future tokens. Padding masks block fake tokens.

Example:

```text
real real real pad pad
```

The model should not attend to padding tokens as if they were content.

In batched training, you often combine masks:

```text
causal mask: blocks future positions
padding mask: blocks pad positions
combined mask: blocks either kind of illegal position
```

Masking is not only about correctness. It also prevents meaningless padding from
becoming an accidental feature.

## Attention Does Not Know Order

Without positional information, self-attention is permutation-equivariant.

Informal meaning:

```text
If you reorder the tokens, attention reorders its outputs the same way.
```

The mechanism compares content, but it does not inherently know:

```text
first token
previous token
next token
distance of 20 tokens
beginning of document
```

Position information gives the model a way to reason about order.

## Learned Absolute Position Embeddings

One simple method:

```text
token_embedding + position_embedding
```

For position `i`, use a learned vector:

```text
pos[i]: (C)
```

Then:

```text
x[i] = token_embed[token_id[i]] + pos[i]
```

Strength:

```text
simple and effective within trained context length
```

Weakness:

```text
positions beyond the trained table are not naturally defined
```

## Sinusoidal Position Encodings

The original Transformer used fixed sinusoidal encodings.

The idea:

```text
each position gets a deterministic pattern of sine and cosine values
```

Different dimensions vary at different frequencies. This gives the model a
structured signal about absolute and relative position.

Strength:

```text
no learned position table required
```

Weakness:

```text
not the dominant method in many modern decoder-only LLMs
```

## Rotary Position Embeddings

Rotary position embeddings, or RoPE, rotate query and key vectors based on token
position.

High-level intuition:

```text
position changes the angle of Q and K
dot products then carry relative-position information
```

This is why RoPE is popular in decoder-only LLMs. It injects position into the
matching operation itself, not just into the token representation before
attention.

Operationally:

```text
Q, K -> apply position-dependent rotations -> attention scores
```

Values are usually not rotated.

## Relative Position Bias

Relative methods add information based on distance between query and key
positions.

Instead of asking only:

```text
what token is this?
```

the attention score can also depend on:

```text
how far away is this token from the query?
```

This is useful because many language patterns are distance-sensitive.

## ALiBi

ALiBi adds a linear bias to attention scores based on distance.

High-level idea:

```text
farther past tokens receive larger negative bias
```

This creates a recency bias without adding position embeddings to token vectors.
One motivation is length extrapolation: training on shorter contexts while
generalizing better to longer ones.

## Position Method Tradeoffs

Ask:

- Does it support longer context than training?
- Does it add learned parameters?
- Does it change Q/K matching?
- Does it add attention-score bias?
- How does it behave under interpolation or extrapolation?
- Is it compatible with the model family you are using?

No position method is universally best. It is part of the architecture contract.

## Debugging Position and Mask Bugs

Tests:

1. For each query row, assert future positions have zero attention weight after
   softmax.
2. Assert padding positions receive zero attention weight.
3. Train with and without the causal mask on a toy task and compare suspiciously
   low loss.
4. Shift tokens and confirm outputs change.
5. Visualize attention weights for a short sequence.
6. Confirm generation uses the same positional convention as training.

## Research Trail

- "Attention Is All You Need" used sinusoidal position encodings and causal
  masking for decoder self-attention:
  https://arxiv.org/abs/1706.03762
- RoFormer introduced rotary position embeddings:
  https://arxiv.org/abs/2104.09864
- ALiBi proposed attention with linear biases for length extrapolation:
  https://arxiv.org/abs/2108.12409
- T5 used relative position bias in a text-to-text transformer:
  https://arxiv.org/abs/1910.10683

## Practice

1. Draw the causal mask for sequence length `5`.
2. Explain what each row can attend to.
3. Show why the mask must be applied before softmax.
4. Explain the difference between causal masks and padding masks.
5. Explain why attention without position information cannot know token order.
6. Compare learned absolute positions, sinusoidal positions, RoPE, and ALiBi.
7. Write two assertions that would catch a broken causal mask.

## Project Checkpoint

Add a causal mask and positional information to your attention implementation.
Include a mask matrix, a row-wise attention-weight check, and a short explanation
of the position method you chose.
