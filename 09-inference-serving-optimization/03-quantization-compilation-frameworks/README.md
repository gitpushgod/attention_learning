# 09.3 Quantization, Compilation, and Frameworks

## Purpose

Inference optimization changes how the same model is represented or executed. The goal is not "make numbers smaller" or "use a faster framework" in isolation. The goal is to preserve acceptable model behavior while improving latency, throughput, memory use, operational reliability, or cost.

Optimization work should always specify:

```text
What changes?
What metric improves?
What quality check protects us?
What workload is this true for?
```

## The Optimization Surface

Inference can be optimized at several layers:

- model architecture: MQA, GQA, sliding-window attention, MoE routing
- numeric representation: FP16, BF16, FP8, INT8, INT4, 2-bit KV
- kernel implementation: FlashAttention, fused MLPs, custom decode kernels
- graph execution: compilation, operator fusion, CUDA graphs
- memory management: paged KV cache, prefix caching, offload, eviction
- scheduling: continuous batching, prefill chunking, priority queues
- decoding algorithm: speculative decoding, Medusa-style heads
- deployment topology: tensor parallelism, pipeline parallelism, replicas

Most real serving gains come from combining several of these.

## Precision Formats

Common inference formats:

- FP32: high precision, expensive
- FP16: common GPU inference format
- BF16: wider exponent than FP16, common for training and inference
- FP8: increasingly common on modern accelerators
- INT8: common quantized inference format
- INT4 / 4-bit: common for weight compression
- 2-bit or 3-bit: more aggressive, usually requires careful methods

Lower precision can reduce:

- model memory
- memory bandwidth
- cache footprint
- communication cost

But lower precision can increase:

- numerical error
- calibration complexity
- kernel complexity
- quality risk

## Weight Quantization

Weight quantization compresses model parameters.

Example:

```text
FP16 weights: 16 bits per parameter
INT8 weights: 8 bits per parameter
INT4 weights: 4 bits per parameter
```

This helps because weights are read during inference. Smaller weights can improve memory footprint and bandwidth use.

Important distinctions:

- post-training quantization: quantize after training
- quantization-aware training: train with quantization effects included
- per-tensor quantization: one scale for a tensor
- per-channel quantization: separate scales by channel
- group-wise quantization: separate scales by groups of values

The more granular the scale, the better the fit can be, but the more metadata and complexity you add.

## Activation Quantization

Activation quantization compresses intermediate values. It can improve throughput, but it is harder than weight quantization because activations depend on the input and can have outliers.

Activation outliers matter because one extreme value can force a large scale, wasting precision for ordinary values.

This is why many practical methods treat weights and activations differently.

## KV Cache Quantization

KV cache quantization compresses the keys and values stored during autoregressive inference.

This is different from weight quantization:

- weights are static
- KV cache is generated online
- KV size grows with context and concurrency
- KV quality directly affects attention behavior
- cache compression can reduce both memory capacity pressure and memory traffic

KV quantization becomes more important as context lengths grow. A model with heavily quantized weights can still run out of memory because its KV cache is large.

## Distortion: What Should Quantization Preserve?

Naively, you might minimize reconstruction error:

```text
original vector close to reconstructed vector
```

For attention, the relevant quantity is often:

```text
q dot k
```

For vector search, the relevant quantity may be:

```text
cosine similarity or inner product
```

This is why some quantization research focuses on preserving inner products rather than only minimizing mean-squared error.

## KIVI in Context

KIVI proposes tuning-free 2-bit KV cache quantization. Its contribution is not merely "use fewer bits." It studies KV cache distributions and uses different grouping strategies:

- key cache: per-channel quantization
- value cache: per-token quantization

The reported result is lower peak memory and higher throughput in evaluated LLM serving workloads while preserving quality closely.

Practical lesson:

```text
Quantization granularity should match the tensor's statistical structure.
```

Reference: https://arxiv.org/abs/2402.02750

## TurboQuant in Context

TurboQuant is a vector quantization approach from Google Research aimed at online compression of high-dimensional vectors. It is relevant to both:

- KV cache compression
- vector database / nearest-neighbor search compression

The problem:

```text
High-dimensional vectors are expensive to store and move.
But attention and retrieval depend on their geometric relationships.
```

TurboQuant's distilled approach:

1. Randomly rotate vectors so coordinate behavior becomes more predictable.
2. Use scalar quantizers that are near-optimal for the induced coordinate distribution.
3. Add a QJL-based residual correction stage when unbiased inner-product estimation matters.
4. Keep the method online and data-oblivious so it can apply to vectors produced dynamically during inference.

Why it matters for KV cache:

```text
During decode, the model repeatedly reads cached keys and values.
If those vectors are smaller and their attention-relevant geometry is preserved,
the system can support longer contexts, larger batches, or lower memory traffic.
```

Important caution:

Research claims must be validated on your workload. Long-context retrieval, code generation, tool calling, mathematical reasoning, and multi-step agents may have different sensitivity to KV compression.

References:

- Google Research post: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- TurboQuant paper: https://arxiv.org/abs/2504.19874

## Compilation

Compilation and graph optimization reduce overhead and fuse operations.

Examples:

- `torch.compile`
- ONNX Runtime
- TensorRT
- TensorRT-LLM
- XLA
- TVM-style compilation stacks

Common benefits:

- fewer Python overheads
- fused kernels
- better memory planning
- constant folding
- optimized layout choices
- hardware-specific kernels

Common risks:

- unsupported dynamic shapes
- long compile times
- graph breaks
- numerical differences
- deployment complexity
- harder debugging

Compilation helps most when the computation graph is stable enough to optimize. LLM serving has dynamic pieces: variable prompt lengths, variable decode lengths, masks, cache updates, and sampling. Good inference frameworks specialize around those patterns.

## Kernels and Fusion

A kernel is a low-level operation executed on the accelerator. Fusing operations means combining several operations into one kernel to avoid extra memory reads and writes.

Example:

```text
separate:
  matmul -> add bias -> activation -> multiply -> matmul

fused:
  one optimized kernel or smaller set of kernels
```

The math may be the same, but memory movement changes.

FlashAttention is the classic attention example: it computes exact attention while reducing memory traffic by tiling through GPU memory hierarchy.

References:

- FlashAttention: https://arxiv.org/abs/2205.14135
- FlashAttention-2: https://arxiv.org/abs/2307.08691

## Speculative Decoding

Speculative decoding is an algorithmic optimization rather than a numeric one.

Flow:

```text
draft model proposes several tokens
target model verifies them in parallel
accepted tokens are appended
rejected token falls back to target distribution
```

The benefit comes from advancing by multiple tokens per expensive target-model verification. The method can preserve the target distribution under the correct sampling rule.

When it helps:

- draft model is much cheaper
- draft model guesses target tokens well
- verification can batch proposed tokens efficiently
- acceptance rate is high

When it may not help:

- target model is already small
- draft model is inaccurate
- prompts cause difficult token distributions
- serving stack overhead dominates
- batching many independent users already saturates the GPU

Reference: https://proceedings.mlr.press/v202/leviathan23a.html

## Medusa-Style Multiple Heads

Medusa-style decoding adds extra prediction heads that propose future tokens from the same backbone. Instead of using a separate draft model, the model learns to produce candidate continuations.

High-level tradeoff:

- less need to maintain a separate draft model
- may require fine-tuning or architecture additions
- verification is still needed
- speedup depends on acceptance behavior and implementation

Reference: https://arxiv.org/abs/2401.10774

## Framework Map

### PyTorch Eager

Best for:

- research
- changing model code frequently
- debugging
- small-scale experiments

Weaknesses:

- Python overhead
- less optimized serving
- manual batching and cache management

### PyTorch Compiled

Best for:

- models close to PyTorch
- moderate optimization without changing stack completely
- stable graph regions

Weaknesses:

- graph breaks
- dynamic shape challenges
- compile-time overhead

### ONNX Runtime

Best for:

- portable graph deployment
- non-LLM models
- cross-platform optimized inference

Weaknesses:

- export friction
- custom op gaps
- LLM-specific serving may require more infrastructure

### TensorRT

Best for:

- NVIDIA deployment
- optimized static or semi-static engines
- strict latency targets

Weaknesses:

- engine build complexity
- hardware-specific deployment
- dynamic model changes are less convenient

### TensorRT-LLM

Best for:

- NVIDIA LLM serving
- paged KV cache
- in-flight batching
- FP8/INT8/INT4-oriented optimized paths
- multi-GPU inference

Reference: https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html

### vLLM

Best for:

- high-throughput LLM serving
- continuous batching
- paged KV cache
- OpenAI-compatible APIs
- many standard Hugging Face models

Reference: https://arxiv.org/abs/2309.06180

### Triton Inference Server

Best for:

- model serving infrastructure
- ensembles
- multi-model deployments
- metrics and production rollout patterns

Weaknesses:

- not by itself an LLM-specific optimizer
- still needs a backend/runtime strategy

### llama.cpp

Best for:

- local inference
- CPU or consumer GPU deployments
- quantized open-weight models
- edge experiments

Weaknesses:

- different tradeoffs from datacenter serving
- not the same concurrency story as hosted GPU serving

## Practice

Compare when you would use:

- PyTorch eager
- PyTorch compiled
- TensorRT-LLM
- vLLM
- llama.cpp

For each, specify:

- target hardware
- expected traffic
- model-change frequency
- latency target
- throughput target
- engineering complexity

## Project Checkpoint

Write an inference framework selection report for three deployment scenarios:

1. research prototype
2. high-throughput public chat API
3. local private assistant

For each, include:

- framework choice
- dtype or quantization choice
- KV cache strategy
- batching strategy
- benchmark plan
- quality validation plan
