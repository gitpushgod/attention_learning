# Module 9: Inference, Serving, and Optimization

## Submodules

- [09.1 Decoding and KV Cache](01-decoding-kv-cache/README.md)
- [09.2 Batching, Queues, and Streaming](02-batching-queues-streaming/README.md)
- [09.3 Quantization, Compilation, and Frameworks](03-quantization-compilation-frameworks/README.md)
- [09.4 Serving Benchmarks](04-serving-benchmarks/README.md)
- [Research Brief: KV Cache, Long-Context Inference, and Compression](research-brief.md)

## Goal

Understand how trained models become fast, reliable, cost-aware services.

Training asks:

```text
How do we update parameters efficiently?
```

Inference asks:

```text
How do we use fixed parameters to answer many user requests with acceptable latency, throughput, quality, and cost?
```

Those are different engineering problems. During training, the same tensor shapes repeat many times. During serving, requests arrive at irregular times, prompts have different lengths, users disconnect, generation lengths are unknown, and the system must keep latency predictable while sharing expensive accelerators across many concurrent sequences.

## The Core Inference Loop

An autoregressive language model generates one token at a time:

```text
prompt
-> model forward pass
-> next-token distribution
-> choose token
-> append token
-> repeat
```

If the model generates 500 tokens, there are 500 sequential decode decisions. That serial dependency is the central challenge: token `t + 1` cannot be generated until token `t` is known.

The system still has parallelism:

- the prompt can be processed in parallel during prefill
- matrix multiplies are parallel inside each forward pass
- many users can be batched together
- speculative decoding can verify multiple proposed tokens at once
- tensor, pipeline, and expert parallelism can split work across devices

But one request's visible output is still a sequence of dependent token decisions.

## Prefill and Decode

LLM inference has two major phases.

Prefill:

```text
process all prompt tokens
build the initial KV cache
produce logits for the next token
```

Decode:

```text
process one newly generated token
append its key/value states to the cache
produce logits for the next token
repeat
```

Prefill is often compute-heavy because the model processes many prompt tokens. Decode is often memory-bandwidth-heavy because each new token must attend over prior cached keys and values.

This distinction matters for metrics:

- prefill strongly affects time to first token
- decode strongly affects tokens per second and inter-token latency
- long prompts stress prefill and KV memory
- long outputs stress decode and KV memory growth

## KV Cache: The Serving Bottleneck

In a decoder transformer, each layer computes keys and values for every token. During generation, previous tokens do not change. The model can store their keys and values instead of recomputing them every step.

That stored state is the key-value cache, usually called the KV cache.

The KV cache saves compute, but it consumes memory that grows with:

```text
batch size
* sequence length
* number of layers
* number of KV heads
* head dimension
* 2 for K and V
* bytes per element
```

A useful formula:

```text
KV bytes per token =
  layers * kv_heads * head_dim * 2 * bytes_per_element
```

Then:

```text
total KV bytes =
  batch_size * sequence_length * KV bytes per token
```

For a model with:

```text
layers = 32
kv_heads = 8
head_dim = 128
dtype = fp16 = 2 bytes
```

KV bytes per token:

```text
32 * 8 * 128 * 2 * 2 = 131,072 bytes = 128 KiB
```

At 32,000 tokens:

```text
32,000 * 128 KiB ~= 4 GiB
```

That is for one active sequence. This is why long-context serving and high concurrency become memory problems quickly.

## Why KV Cache Optimization Is So Active

Several trends are colliding:

- context windows are growing
- agents keep longer histories
- retrieval adds large prompt payloads
- users expect streaming responses
- serving systems batch many concurrent requests
- GPUs are expensive and memory bandwidth is precious
- model weights are increasingly quantized, making KV cache a larger share of memory

Once weights are compressed to 8-bit, 4-bit, FP8, or lower, the KV cache can become the dominant active memory cost for long-context workloads.

Recent research and systems work attacks this from several angles:

- better memory allocation: PagedAttention and vAttention
- better kernels: FlashAttention and decode-specialized kernels
- fewer KV heads: MQA and GQA
- smaller KV values: KV cache quantization such as KIVI and TurboQuant
- fewer cached tokens: eviction, sliding windows, sink tokens, prompt compression
- fewer decode steps: speculative decoding, Medusa-style heads
- fewer full-depth prompt states: new layer-asymmetric policies such as SPEED

## PagedAttention and Memory Management

PagedAttention, introduced with vLLM, treats KV cache memory more like virtual memory pages. Instead of reserving one large contiguous region per request, the system stores cache blocks in fixed-size chunks and maps each sequence's logical tokens to physical blocks.

The reason is fragmentation. Requests have different prompt lengths and generate different numbers of tokens. If each request reserves memory for its maximum possible length, much of that memory is unused. If cache regions must be contiguous, allocation and freeing become difficult under dynamic traffic.

PagedAttention's big idea:

```text
logical token blocks for a sequence
-> block table
-> physical KV blocks in GPU memory
```

This enables higher effective batch sizes by reducing wasted KV memory. The original vLLM paper reports 2-4x throughput gains over prior systems at similar latency in its evaluated settings.

References:

- PagedAttention / vLLM paper: https://arxiv.org/abs/2309.06180
- vLLM paged attention design notes: https://docs.vllm.ai/en/v0.18.0/design/paged_attention/

## vAttention: Another Direction

vAttention argues that PagedAttention solves fragmentation but introduces non-contiguous KV cache layouts that can complicate kernels. Its alternative keeps the KV cache contiguous in virtual memory while using CUDA virtual memory management to allocate physical memory on demand.

The lesson is important even if you never implement it:

```text
KV cache optimization is both a model problem and an operating-systems-style memory-management problem.
```

Reference: https://arxiv.org/abs/2405.04437

## Quantization and TurboQuant

Quantization stores numbers with fewer bits. For inference, there are several targets:

- weights
- activations
- KV cache
- embedding vectors for retrieval

KV cache quantization is especially interesting because cached keys and values are generated online. They are not a fixed static weight matrix that can be preprocessed once. A serving system must compress them as requests run.

KIVI studied KV cache distributions and proposed an asymmetric 2-bit approach: keys are quantized per-channel, values per-token. Its paper reports lower peak memory and higher throughput while preserving quality in evaluated LLMs.

Reference: https://arxiv.org/abs/2402.02750

TurboQuant, from Google Research, pushes this line further. The March 24, 2026 Google Research post introduces a family of theoretically grounded quantization algorithms for vector compression, with applications to KV cache compression and vector search. The associated paper frames TurboQuant as online vector quantization with near-optimal distortion. It uses random rotations, scalar quantizers derived from the induced coordinate distribution, and a Quantized Johnson-Lindenstrauss residual stage for unbiased inner-product estimation.

Distilled:

```text
The serving problem:
  Attention depends on inner products between queries and cached keys.

The compression problem:
  Store cached vectors in fewer bits without corrupting those inner products too much.

TurboQuant's angle:
  Use geometry and randomized transforms so low-bit compressed vectors preserve the quantities attention and vector search care about.
```

The paper reports quality-neutral KV cache compression around 3.5 bits per channel and marginal degradation around 2.5 bits per channel in its evaluated setup, plus strong long-context retrieval results. Treat those as research claims to validate on your own models, prompts, decoding settings, and quality metrics before production use.

References:

- Google Research TurboQuant post: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- TurboQuant paper: https://arxiv.org/abs/2504.19874
- QJL paper link from Google post: https://arxiv.org/abs/2406.03482
- PolarQuant paper link from Google post: https://arxiv.org/abs/2502.02617

## FlashAttention and IO Awareness

Attention is not only about FLOPs. GPU performance often depends on memory movement. FlashAttention made this explicit: reduce reads and writes between high-bandwidth memory and on-chip SRAM by tiling the attention computation.

The key lesson:

```text
An algorithm with the same math can be much faster if it moves data through the memory hierarchy more intelligently.
```

References:

- FlashAttention: https://arxiv.org/abs/2205.14135
- FlashAttention-2: https://arxiv.org/abs/2307.08691

## Speculative Decoding

Speculative decoding attacks the serial decode bottleneck. A smaller or cheaper draft model proposes several tokens. The target model verifies those tokens in parallel. With the right acceptance rule, the output distribution can match the target model's distribution while using fewer target-model forward passes.

The intuition:

```text
small model guesses
large model checks
accepted tokens advance the sequence by more than one step
```

Speculative decoding works best when the draft model is cheap and accurate enough that many proposed tokens are accepted. It works poorly when the draft is too weak, the target distribution is hard to predict, or batching overhead cancels the gain.

Reference: https://proceedings.mlr.press/v202/leviathan23a.html

## Serving Metrics

Measure both user-visible and system-visible behavior.

User-visible:

- time to first token, often abbreviated TTFT
- inter-token latency
- total latency
- streaming smoothness
- error rate
- timeout rate

System-visible:

- output tokens per second
- requests per second
- queue depth
- queue wait time
- GPU utilization
- GPU memory use
- KV cache memory use
- prefill throughput
- decode throughput
- cost per output token

Do not collapse serving to one number. A system can have excellent throughput and unacceptable tail latency. Another can have fast first tokens but poor total completion time.

## Correctness Before Speed

Every optimization should preserve acceptable behavior.

Compare:

- logits on fixed prompts, when deterministic comparison is possible
- generated outputs with fixed seeds and decoding settings
- task metrics
- long-context retrieval behavior
- tool-call correctness
- structured-output validity
- safety or refusal behavior, if relevant
- latency
- memory
- throughput

Speed without quality context is incomplete. Compression without quality measurement is not an optimization; it is an uncontrolled change.

## What You Should Be Able to Do After This Module

You should be able to:

- explain prefill and decode
- calculate KV cache memory for a model
- explain why long context stresses serving systems
- compare contiguous and paged KV cache allocation
- explain what continuous batching does
- reason about queueing and tail latency
- describe speculative decoding and when it helps
- distinguish weight quantization from KV cache quantization
- explain TurboQuant at a high level
- design an inference benchmark that reports quality, latency, throughput, and memory
- choose an inference framework for a deployment scenario
