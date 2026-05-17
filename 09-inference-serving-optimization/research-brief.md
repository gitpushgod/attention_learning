# Module 9 Research Brief: KV Cache, Long-Context Inference, and Compression

This brief distills current inference research into engineering ideas. It is not a substitute for reading the papers. Its job is to help you understand what problem each line of work attacks, what the core mechanism is, and what you would need to validate before using it in a serving stack.

## The Unifying Problem

Modern LLM inference is constrained by a few related bottlenecks:

1. Autoregressive decoding is sequential per request.
2. Long prompts make prefill expensive.
3. Long contexts make KV cache memory large.
4. Decode often becomes memory-bandwidth-bound because cached keys and values must be read repeatedly.
5. Serving traffic is dynamic, so memory allocation and scheduling matter as much as model math.

A useful equation:

```text
KV bytes per token =
  layers * kv_heads * head_dim * 2 * bytes_per_element
```

The `2` is for K and V.

This means KV memory grows linearly with:

- number of active sequences
- sequence length
- layer count
- KV head count
- head dimension
- bytes per element

If a model uses GQA or MQA, `kv_heads` is smaller than query heads. That directly reduces KV cache memory.

## Research Map

The main inference research directions can be grouped by the lever they pull.

```text
Memory allocation:
  PagedAttention, vAttention

Kernel efficiency:
  FlashAttention, FlashAttention-2, decode kernels

Numeric compression:
  KIVI, TurboQuant, FP8/INT8 KV cache

Token/cache reduction:
  sliding windows, sink tokens, eviction, prompt compression

Depth/cache visibility:
  SPEED / layer-asymmetric KV visibility

Decode-step reduction:
  speculative decoding, Medusa-style heads

Serving scheduling:
  continuous batching, prefill chunking, admission control
```

## PagedAttention and vLLM

Reference: https://arxiv.org/abs/2309.06180

### Problem

Serving systems need to batch many requests, but each request has a KV cache that grows and shrinks dynamically. If memory is reserved naively, large parts of the reservation go unused. If memory must be contiguous, fragmentation limits effective capacity.

### Core Idea

PagedAttention borrows from virtual memory. It divides each sequence's KV cache into fixed-size blocks and maps logical sequence blocks to physical GPU memory blocks.

```text
sequence logical block 0 -> physical block 41
sequence logical block 1 -> physical block 07
sequence logical block 2 -> physical block 88
```

The attention kernel follows the block table to read keys and values.

### Why It Matters

Paged allocation reduces memory waste and enables larger effective batches. The original paper reports 2-4x throughput improvements in evaluated settings compared with prior systems at similar latency.

### What To Validate

- block size tradeoffs
- kernel compatibility
- prefix sharing behavior
- throughput under your prompt/output length distribution
- tail latency under load
- memory fragmentation over time

## vAttention

Reference: https://arxiv.org/abs/2405.04437

### Problem

PagedAttention improves allocation, but non-contiguous physical KV blocks complicate attention kernels and memory access patterns.

### Core Idea

vAttention keeps KV cache contiguous in virtual memory while relying on CUDA virtual memory management for on-demand physical allocation.

### Why It Matters

It reframes KV cache management as a virtual-memory problem: keep the programming model simple while avoiding physical memory waste.

### What To Validate

- CUDA virtual memory support on your deployment stack
- interaction with attention kernels
- allocation overheads
- portability
- throughput and latency relative to paged kernels

## FlashAttention and IO-Aware Kernels

References:

- https://arxiv.org/abs/2205.14135
- https://arxiv.org/abs/2307.08691

### Problem

Attention is expensive on long sequences. Raw FLOP counts do not explain all performance because memory reads and writes between GPU memory levels are a major bottleneck.

### Core Idea

FlashAttention tiles attention computation so intermediate attention matrices do not need to be materialized in high-bandwidth memory. It computes exact attention while reducing memory traffic.

FlashAttention-2 improves parallelism and work partitioning.

### Why It Matters

The lesson is bigger than one kernel:

```text
The same mathematical operation can be much faster if data movement is reduced.
```

### What To Validate

- supported head dimensions
- mask type support
- dropout or training support, if relevant
- decode versus prefill performance
- compatibility with paged KV layouts
- numerical behavior under low precision

## KIVI: 2-Bit KV Cache Quantization

Reference: https://arxiv.org/abs/2402.02750

### Problem

KV cache memory grows with context and concurrency. Reducing KV bits can increase batch size and reduce memory traffic, but naive quantization may damage attention.

### Core Idea

KIVI studies KV cache distributions and uses asymmetric grouping:

```text
keys:   per-channel quantization
values: per-token quantization
```

The paper reports a tuning-free 2-bit KV cache method that preserves quality closely in evaluated models and improves throughput by allowing larger batches.

### Why It Matters

KIVI shows that KV cache quantization should respect the different roles and distributions of keys and values.

### What To Validate

- quality on long-context retrieval
- quality on reasoning and tool use
- effect on code generation
- actual compression ratio including metadata
- dequantization overhead
- interaction with paged cache and batching

## TurboQuant

References:

- Google Research post: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- Paper: https://arxiv.org/abs/2504.19874
- QJL: https://arxiv.org/abs/2406.03482
- PolarQuant: https://arxiv.org/abs/2502.02617

### Problem

KV cache and vector databases both store high-dimensional vectors. Compressing those vectors is useful only if the compressed representation preserves the geometry needed by the workload.

For attention:

```text
score = query dot key
```

For vector search:

```text
retrieve vectors with high inner product or cosine similarity
```

So the compression method should preserve inner products and distances, not merely reduce storage.

### Core Idea

TurboQuant is an online vector quantization method with theoretical distortion guarantees.

Distilled process:

1. Randomly rotate the vector.
2. The rotated coordinates have a predictable distribution in high dimensions.
3. Apply efficient scalar quantizers to coordinates.
4. Use a residual stage based on Quantized Johnson-Lindenstrauss when unbiased inner-product estimation is needed.

### Why Random Rotation Helps

Worst-case vectors can have awkward coordinate structure. A random rotation spreads information across coordinates. In high dimensions, each coordinate of a randomly rotated unit vector behaves according to a concentrated distribution. That makes coordinate-wise scalar quantization much more defensible.

The engineering translation:

```text
Make the vector easier to quantize before quantizing it.
```

### Why QJL Matters

Mean-squared reconstruction error and inner-product error are related but not identical. A quantizer that reconstructs vectors well can still introduce bias in inner products. TurboQuant uses a QJL-style residual correction to improve inner-product estimation.

The engineering translation:

```text
Attention cares about q dot k, so fix the part of compression error that biases dot products.
```

### Reported Claims

The Google Research post and paper report strong KV cache compression and long-context results, including quality-neutral behavior at low bit widths in evaluated settings. The paper also connects the method to nearest-neighbor search, where online quantization avoids expensive data-specific codebook training.

### What To Validate

Before production adoption, test:

- exact model family
- prompt template
- tokenizer
- context lengths
- decoding settings
- tool-call correctness
- code generation
- structured JSON
- long-context retrieval
- multi-step reasoning
- safety behavior
- throughput and latency with real kernels
- compression ratio including metadata
- compatibility with serving framework

### How To Think About It

TurboQuant is not simply "3-bit cache." It is a proposal for preserving the geometry of high-dimensional vectors under aggressive online compression. That framing is the important idea.

## SPEED: Shallow Prefill, Deep Decoding

Reference: https://arxiv.org/abs/2605.06105

### Problem

Long prompt tokens are processed during prefill, cached at every layer, and repeatedly attended to during decode. That is expensive.

### Core Idea

SPEED makes prompt-token KV visibility layer-asymmetric. Non-anchor prompt-token KV states are materialized only in lower layers, while decode tokens remain full-depth.

### Why It Matters

This asks a different question from quantization:

```text
Instead of storing every prompt KV state more cheaply,
do we need every prompt KV state at every layer during decode?
```

The paper reports improved TTFT, TPOT, and active KV memory in its controlled study with small average-score change.

### What To Validate

- model-specific layer behavior
- long-context retrieval
- tasks requiring exact earlier context
- robustness across domains
- compatibility with existing checkpoints
- whether fine-tuning is needed

## Speculative Decoding

Reference: https://proceedings.mlr.press/v202/leviathan23a.html

### Problem

Autoregressive decode needs one target-model step per generated token.

### Core Idea

Use a cheaper draft model to propose several tokens. The target model verifies them in parallel. With the correct acceptance/rejection rule, sampling can preserve the target model's output distribution.

### Why It Matters

If several draft tokens are accepted, the target model advances multiple tokens per verification step.

### What To Validate

- draft model cost
- acceptance rate
- target verification efficiency
- interaction with batching
- memory overhead of draft model
- latency at low and high concurrency
- behavior under different sampling temperatures

## Medusa

Reference: https://arxiv.org/abs/2401.10774

### Problem

Maintaining a separate draft model is inconvenient and may not match the target model well.

### Core Idea

Add multiple decoding heads to propose future tokens from the same backbone. The system then verifies candidates.

### Why It Matters

It is a path to speculative-style speedups without a separate draft model, though it can require fine-tuning or architecture modifications.

### What To Validate

- head training cost
- acceptance rates
- quality preservation
- implementation complexity
- serving stack support

## Practical Decision Matrix

Use this table when choosing an optimization.

```text
Problem: TTFT too high on long prompts
Likely levers: prefill chunking, prefix caching, FlashAttention, prompt compression, SPEED-like research

Problem: decode tokens/sec too low
Likely levers: continuous batching, GQA/MQA, KV quantization, speculative decoding, better decode kernels

Problem: GPU memory exhausted at high concurrency
Likely levers: paged KV cache, KV quantization, lower weight precision, admission control, shorter max output

Problem: cost per token too high
Likely levers: batching, quantization, framework switch, speculative decoding, autoscaling

Problem: p99 latency bad
Likely levers: admission control, priority scheduling, prefill/decode isolation, shorter queues, replicas

Problem: long-context quality regresses
Likely levers: inspect KV compression, attention windowing, prompt truncation, retrieval pipeline, model choice
```

## What Good Inference Research Has In Common

Strong inference work usually has all of these:

- identifies the true bottleneck
- changes data movement, memory layout, numeric representation, or scheduling
- preserves model behavior under explicit quality checks
- reports latency and throughput under realistic workloads
- explains when the method does not help
- integrates with existing hardware constraints

The best systems papers do not merely say "faster." They explain what was limiting speed and why the new design changes that limit.
