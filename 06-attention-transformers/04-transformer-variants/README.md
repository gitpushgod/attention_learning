# 06.4 Transformer Variants

## Purpose

Once the basic block is clear, learn how real architectures vary. Most modern language models are recognizably transformer-based, but the details differ: attention pattern, positional method, normalization, MLP, activation, context length strategy, and inference optimization.

The goal is not to memorize every architecture name. The goal is to read a model card or config file and understand what engineering tradeoffs are being made.

## The Three Major Families

### Encoder-Only

Encoder-only models read an input sequence and produce contextual representations for every position.

Common uses:

- classification
- token classification
- retrieval embeddings
- reranking
- representation learning

Attention pattern:

```text
tokens can usually attend bidirectionally
```

That means token `t` can attend to tokens before and after it. This is useful for understanding a complete input, but it is not suitable for ordinary left-to-right generation without modification.

### Decoder-Only

Decoder-only models predict the next token autoregressively.

Common uses:

- chat models
- code generation
- completion
- tool-use agents
- general language modeling

Attention pattern:

```text
token t can attend only to tokens <= t
```

The causal mask makes generation valid: the model cannot look at future target tokens during training.

### Encoder-Decoder

Encoder-decoder models use one stack to encode an input and another stack to generate an output.

Common uses:

- translation
- summarization
- sequence-to-sequence tasks
- tasks where input and output are distinct sequences

The decoder has:

- causal self-attention over generated tokens
- cross-attention to encoder outputs

This architecture is very natural when there is a source sequence and target sequence.

## Attention Variants

### Full Attention

Full attention lets every token attend to every allowed token.

For a sequence of length `T`, the attention matrix is:

```text
T x T
```

This gives strong modeling flexibility but scales quadratically in sequence length. Doubling context length roughly quadruples the attention score matrix size.

### Sliding-Window Attention

Sliding-window attention lets each token attend only to nearby tokens.

Example:

```text
token t attends to tokens t-128 through t
```

This reduces memory and compute for long contexts, but long-range communication becomes harder. Some architectures combine local windows with occasional global tokens or other mechanisms.

### Sparse Attention

Sparse attention uses a selected pattern rather than all pairs.

Possible patterns:

- local blocks
- strided positions
- global tokens
- random connections
- task-specific structure

Sparse attention trades exact full-context interaction for efficiency.

### Multi-Query Attention

In standard multi-head attention, each query head has its own key and value heads.

Multi-query attention shares key and value heads across query heads.

Why this matters:

- during autoregressive inference, keys and values are cached
- sharing K/V reduces KV cache size
- smaller KV cache improves memory bandwidth pressure

Reference: https://arxiv.org/abs/1911.02150

### Grouped-Query Attention

Grouped-query attention is between standard multi-head attention and multi-query attention. Query heads are divided into groups, and each group shares key/value heads.

Intuition:

```text
MHA: every query head has its own K/V
MQA: all query heads share one K/V
GQA: groups of query heads share K/V
```

GQA is popular because it can reduce inference memory costs while preserving more quality than full sharing in many settings.

Reference: https://arxiv.org/abs/2305.13245

## Positional Methods

Transformers need some representation of position because attention alone is permutation-insensitive. Without positional information, the model has no direct way to know whether a token came first or last.

Common methods:

- learned absolute position embeddings
- sinusoidal position embeddings
- rotary position embeddings
- relative position bias
- ALiBi-style attention bias

### Learned Absolute Positions

Learned position embeddings assign each position an embedding vector:

```text
token_embedding[token_id] + position_embedding[position]
```

Simple and effective, but extending context length beyond trained positions can be difficult.

### Sinusoidal Positions

The original Transformer used fixed sine and cosine functions to encode positions. These do not require learned position rows and provide a structured signal across dimensions.

Reference: https://arxiv.org/abs/1706.03762

### Rotary Position Embeddings

Rotary position embeddings, often called RoPE, rotate query and key vectors according to position. RoPE is widely used in decoder-only LLMs because it gives attention a relative-position-friendly structure.

Reference: https://arxiv.org/abs/2104.09864

## Normalization Variants

### LayerNorm

LayerNorm normalizes activations across the feature dimension. It was used in the original Transformer design.

### RMSNorm

RMSNorm normalizes by root mean square without subtracting the mean. It is common in modern LLMs because it is simple and efficient.

Reference: https://arxiv.org/abs/1910.07467

The practical question is not "which norm is universally best?" but:

```text
What does this architecture use, and where is the norm placed?
```

Pre-norm versus post-norm can change training stability.

## MLP Variants

The feed-forward part of a transformer block is often a large fraction of parameters and compute.

Classic transformer MLP:

```text
x -> linear up -> activation -> linear down
```

Modern variants often use gated MLPs such as SwiGLU.

Gated MLP intuition:

```text
one projection creates candidate features
another projection gates which features pass through
```

This can improve quality for a similar compute budget, depending on architecture and scale.

## Mixture of Experts

Mixture-of-experts models route tokens through a subset of expert MLPs.

Instead of every token using the same dense MLP, a router chooses one or more experts:

```text
token representation -> router -> selected expert MLPs
```

The promise:

- more parameters
- less compute per token than activating all parameters

The difficulty:

- routing stability
- load balancing
- distributed systems complexity
- inference serving complexity

MoE is both a modeling idea and a systems problem.

## Architecture Comparison Table

When comparing transformer variants, fill out:

```text
model family:
encoder/decoder/encoder-decoder:
attention pattern:
positional method:
normalization:
MLP type:
activation:
context length:
KV cache strategy:
intended use:
training implication:
inference implication:
```

This turns architecture names into concrete design choices.

## Inference Implications

During autoregressive generation, the model produces one token at a time. It caches previous keys and values so it does not recompute the entire prefix every step.

KV cache size grows with:

```text
batch size * sequence length * number of layers * number of KV heads * head dimension
```

This is why MQA and GQA matter. They reduce the number of KV heads, which reduces cache memory.

Architecture is not only about training loss. It affects serving cost, latency, throughput, and maximum context length.

## Practice

Pick one real transformer architecture and identify:

- major family
- attention type
- positional method
- MLP type
- normalization
- context length strategy
- inference implications

Then write one paragraph explaining why those choices make sense for the model's intended use.

## Project Checkpoint

Write an architecture comparison for three transformer families:

1. encoder-only
2. decoder-only
3. encoder-decoder

For each, include:

- what it is best at
- what it is not best at
- how attention is masked
- whether it naturally generates text
- how it would be served in production
