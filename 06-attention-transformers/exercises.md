# Module 6 Exercises

These exercises should make transformer mechanics concrete. Always write shapes. Many transformer bugs are not conceptual misunderstandings; they are axis, mask, and reshape mistakes.

## Section A: Attention Concepts

1. Explain Q, K, and V without formulas.
2. Explain attention using formulas.
3. In one sentence, explain what the attention score matrix represents.
4. Why does softmax run over the key dimension?
5. Why do attention weights sum to 1 across each row?
6. Why does scaled dot-product attention divide by `sqrt(d_head)`?
7. What happens if scores are extremely large before softmax?
8. Why can attention be understood as content-based retrieval?

## Section B: Causal Masking and Positions

1. Why does causal masking matter for next-token prediction?
2. Draw a `5 x 5` causal mask.
3. Which entries should be blocked for query position 2?
4. Explain why training becomes invalid if a decoder can attend to future tokens.
5. Why does attention need positional information?
6. Compare learned absolute position embeddings and rotary position embeddings at a high level.
7. Give one example where relative position matters more than absolute position.

## Section C: Multi-Head Shapes

Use:

```text
B = 2
T = 4
C = 12
H = 3
```

Answer:

1. What is `D`?
2. What is the shape of `x`?
3. What is the raw shape of `q` after a linear projection?
4. What is the shape of `q` after splitting into heads?
5. What is the shape of attention scores?
6. What is the shape after `weights @ v`?
7. What is the shape after merging heads?
8. Why must `C % H == 0` in the simple implementation?

## Section D: Transformer Blocks

1. Write the equations for a pre-norm transformer block.
2. Write the equations for a post-norm transformer block.
3. What does attention do that the MLP does not?
4. What does the MLP do that attention does not?
5. Why are residual connections important?
6. Why can the MLP be applied independently at each token position?
7. Which part of the block mixes information across sequence positions?

## Section E: Coding

1. Implement single-query attention in plain Python.
2. Implement full self-attention over a sequence.
3. Add a causal mask.
4. Reimplement the same attention in NumPy.
5. Reimplement the same attention in PyTorch.
6. Add multi-head splitting and merging.
7. Add an output projection.
8. Add a tiny MLP.
9. Add residual connections and normalization.
10. Add shape assertions for every intermediate tensor.

## Section F: Debugging

1. Intentionally remove the causal mask and explain how training becomes invalid.
2. Intentionally transpose the wrong attention axis and inspect the shape error.
3. Set attention scores to huge values and observe softmax saturation.
4. Compare attention weights before and after positional embeddings.
5. Remove the output projection and explain what changed.
6. Use a mask with the wrong shape and inspect how broadcasting behaves.
7. Try `view` after a transpose in PyTorch and explain when `.contiguous()` or `reshape` is needed.

## Section G: Architecture Variants

1. Compare encoder-only, decoder-only, and encoder-decoder transformers.
2. Explain why decoder-only models are natural for chat completion.
3. Explain why encoder-only models are natural for classification or embeddings.
4. Explain why encoder-decoder models are natural for translation.
5. Explain the inference benefit of multi-query or grouped-query attention.
6. Explain why KV cache size matters for serving.
7. Pick one transformer variant and describe the tradeoff it makes.
