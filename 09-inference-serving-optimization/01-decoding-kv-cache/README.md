# 09.1 Decoding and KV Cache

## Purpose

Inference for autoregressive models is shaped by sequential decoding and KV-cache memory. If you understand the KV cache, most LLM serving bottlenecks become easier to reason about.

The central tension:

```text
KV cache saves compute, but it spends memory.
```

For short prompts and low concurrency, the cache may be uninteresting. For long-context chat, agents, retrieval-heavy prompts, and high-throughput serving, it can dominate the system.

## Autoregressive Decoding

A decoder-only language model represents:

```text
P(next_token | previous_tokens)
```

Generation repeats:

```text
tokens = prompt_tokens

while not done:
    logits = model(tokens)
    next_token = sample_or_select(logits[-1])
    tokens.append(next_token)
```

The naive version recomputes the whole prompt and all generated tokens on every step. That is wasteful because old token representations do not need to be recomputed from scratch.

## Prefill

Prefill processes the prompt.

Input:

```text
prompt tokens: (B, T_prompt)
```

The model runs over the full prompt and produces:

- logits for the next token
- key/value tensors for every prompt token at every layer

Prefill is usually parallel across prompt positions because the GPU can process many tokens in one forward pass. It can still be expensive for long prompts, but it has more matrix-multiply parallelism than single-token decode.

Prefill strongly affects:

- time to first token
- prompt processing throughput
- initial KV cache allocation
- long-context cost

## Decode

Decode generates one token at a time.

At each step:

```text
new token -> model forward for one position -> logits -> choose next token
```

The model does not receive the whole sequence as fresh computation. Instead, it receives:

- the newest token
- the KV cache from previous tokens

Decode strongly affects:

- inter-token latency
- output tokens per second
- total generation time
- KV cache growth
- memory bandwidth pressure

## Why the KV Cache Exists

In self-attention, every layer computes:

```text
Q = X W_q
K = X W_k
V = X W_v
```

During generation, old tokens do not change. Their keys and values at each layer do not need to be recomputed for each new token.

Without KV cache, step `t` processes all `t` tokens again.

With KV cache, step `t` computes only the new token's K and V, then attends the new query to cached K and V:

```text
new q_t attends to cached k_1 ... k_t
new output uses cached v_1 ... v_t
```

This changes decode from "recompute everything" to "append and read cache."

## What Is Stored?

For each layer, store:

```text
K cache: (batch, kv_heads, sequence, head_dim)
V cache: (batch, kv_heads, sequence, head_dim)
```

Some frameworks use different memory layouts for performance, such as:

```text
(num_blocks, kv_heads, head_dim, block_size)
```

or separate layouts for K and V. The conceptual contents are the same: previous keys and previous values.

## KV Cache Memory Formula

For one token:

```text
KV bytes per token =
  layers * kv_heads * head_dim * 2 * bytes_per_element
```

The `2` is for K and V.

For a full batch:

```text
total KV bytes =
  batch_size * sequence_length * layers * kv_heads * head_dim * 2 * bytes_per_element
```

If the model uses grouped-query attention, `kv_heads` may be much smaller than query heads. That is one reason GQA and MQA matter for serving.

## Worked Example: Small Model

Assume:

```text
layers = 12
kv_heads = 12
head_dim = 64
dtype = fp16 = 2 bytes
sequence_length = 2048
batch_size = 4
```

Bytes per token:

```text
12 * 12 * 64 * 2 * 2 = 36,864 bytes = 36 KiB
```

Total:

```text
4 * 2048 * 36 KiB = 288 MiB
```

That is only the KV cache. It does not include model weights, activations, allocator overhead, temporary buffers, CUDA graphs, framework overhead, or fragmentation.

## Worked Example: Long Context

Assume:

```text
layers = 32
kv_heads = 8
head_dim = 128
dtype = fp16 = 2 bytes
sequence_length = 128000
batch_size = 1
```

Bytes per token:

```text
32 * 8 * 128 * 2 * 2 = 131,072 bytes = 128 KiB
```

Total:

```text
128000 * 128 KiB = 16 GiB
```

One long request can consume many gigabytes of KV memory. With concurrent users, memory pressure becomes severe.

## Why Decode Is Often Memory-Bandwidth Bound

At each decode step, the model must read cached keys and values from memory. For long contexts, the amount of data read per generated token can be large.

The GPU's compute units may be capable of more math than the memory system can feed. In that case, the decode step is not limited by raw FLOPs. It is limited by moving KV cache data from high-bandwidth memory into compute.

This is why KV cache compression can improve speed, not only memory capacity. Smaller cache entries mean less memory traffic.

## Contiguous KV Cache

A simple cache reserves a large tensor:

```text
(max_batch, layers, 2, kv_heads, max_seq_len, head_dim)
```

Advantages:

- simple indexing
- compatible with many kernels
- easy to reason about

Problems:

- wastes memory when sequences are shorter than `max_seq_len`
- hard to handle many variable-length requests
- fragmentation and over-reservation reduce concurrency

TensorRT-LLM documentation describes contiguous KV cache as a monolithic tensor and notes that it can use much more memory than needed for shorter sequences.

Reference: https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html

## Paged KV Cache

Paged KV cache splits memory into fixed-size blocks.

Conceptually:

```text
request logical tokens:
  block 0 -> physical block 18
  block 1 -> physical block 03
  block 2 -> physical block 91
```

Advantages:

- less memory waste
- easier dynamic allocation
- blocks can be recycled when requests finish
- supports higher concurrency
- enables cache sharing for common prefixes in some systems

Costs:

- more complex indexing
- kernels must understand block tables
- memory access pattern may be less straightforward

Reference: https://arxiv.org/abs/2309.06180

## Prefix Caching

Many requests share a prefix:

```text
system prompt
tool instructions
retrieved policy text
common few-shot examples
```

Prefix caching reuses KV states for repeated prefixes. This can reduce prefill cost and time to first token when many requests begin the same way.

Challenges:

- exact prefix matching
- cache invalidation
- memory accounting
- privacy and tenant isolation
- interaction with sampling and adapters

Do not treat prefix caching as just a string cache. It caches model-internal states tied to model weights, tokenizer, prompt template, dtype, and sometimes adapter state.

## Sliding Window and Sink Tokens

Some models or serving systems keep only a window of recent KV cache tokens:

```text
keep last N tokens
discard older tokens
```

This limits memory growth, but the model loses direct access to old tokens.

StreamingLLM-style approaches preserve a small set of early "sink" tokens plus a recent window:

```text
sink tokens + recent window
```

The intuition is that some early tokens stabilize attention patterns, while the recent window carries local context. Whether this is acceptable depends on the model, task, and context requirements.

## KV Cache Quantization

KV cache quantization stores keys and/or values in lower precision.

Example:

```text
fp16 KV: 16 bits per value
int8 KV: 8 bits per value
4-bit KV: 4 bits per value
2-bit KV: 2 bits per value
```

Compression ratio is not always exactly `old_bits / new_bits` because many methods store scales, zero points, codebooks, residuals, or alignment padding.

The quality risk is direct: attention depends on dot products between queries and keys, and output depends on weighted sums of values. If quantization distorts keys or values too much, generation quality can degrade.

## KIVI

KIVI is a tuning-free 2-bit KV cache quantization method. The key empirical observation from the paper is asymmetric structure:

- key cache works better with per-channel quantization
- value cache works better with per-token quantization

This is a useful lesson: keys and values are not interchangeable blobs. They affect attention differently and can have different value distributions.

Reference: https://arxiv.org/abs/2402.02750

## TurboQuant

TurboQuant is an online vector quantization method from Google Research. It targets high-dimensional vectors where preserving geometry matters, including KV cache vectors and vector search embeddings.

The key ideas:

- random rotation makes worst-case vectors look statistically nicer coordinate-wise
- scalar quantizers can then be applied efficiently per coordinate
- an additional 1-bit QJL residual stage addresses bias in inner-product estimation
- the method is data-oblivious and online, which is important for KV cache values generated during inference

For KV cache, the relevant quantity is not just reconstruction error. Attention uses inner products:

```text
score = q dot k
```

So a KV quantizer should preserve attention-relevant inner products, not merely make compressed vectors look close under a generic metric.

References:

- Google Research TurboQuant post: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- TurboQuant paper: https://arxiv.org/abs/2504.19874

## SPEED and Layer-Asymmetric KV Visibility

A 2026 paper, "Shallow Prefill, Deep Decoding," explores a different idea: prompt tokens may not need full-depth KV visibility in every upper layer during decode. The proposed SPEED policy materializes non-anchor prompt-token KV states only in lower layers while keeping decode tokens full-depth.

Distilled:

```text
Do not only ask how to store every KV state cheaper.
Also ask whether every prompt-token KV state must be visible at every layer during decode.
```

The paper reports reduced TTFT, TPOT, and active KV memory in its Llama-3.1-8B study with small average-score change. This is frontier research, so treat it as an idea to study and validate, not a default production recipe.

Reference: https://arxiv.org/abs/2605.06105

## KV Cache Correctness Invariants

For a KV cache simulator or implementation, assert:

- cache length increases by one per decoded token
- each layer has a K and V cache
- K and V have matching sequence length
- cache dtype matches the intended storage type
- dequantized cache has the shape expected by attention
- causal attention never reads future positions
- finished requests release or recycle cache blocks
- prefix cache hits use the same model, tokenizer, and prompt template

## Practice

Estimate KV-cache memory for:

```text
layers = 24
kv_heads = 8
head_dim = 128
sequence_length = 8192
batch_size = 16
dtype = fp16
```

Then recompute for:

- int8 KV cache
- 4-bit KV cache, ignoring overhead
- GQA with `kv_heads = 4`

Explain which change saves memory and which might risk quality.

## Project Checkpoint

Build a KV-cache simulator that appends one token at a time.

Include:

- prefill phase
- decode phase
- per-layer K and V storage
- memory estimate per request
- memory estimate for concurrent requests
- block allocator simulation
- optional quantized cache size estimate
- assertions for cache length and shape
