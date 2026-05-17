# 10.4 CUDA, Triton, and TensorRT

## Purpose

Learn where lower-level GPU tools fit in the AI stack. Most AI engineers should start with PyTorch, but the performance stack below PyTorch matters. CUDA, Triton, TensorRT, and TensorRT-LLM solve different problems.

## The Stack

```text
model code
-> PyTorch / JAX / TensorFlow
-> compiler/runtime
-> CUDA libraries and kernels
-> GPU hardware
```

You can optimize at several levels:

- write better PyTorch
- use `torch.compile`
- use optimized libraries
- write Triton kernels
- write CUDA kernels
- build TensorRT engines
- use LLM-specific runtimes such as TensorRT-LLM or vLLM

The lower you go, the more control you get and the more complexity you own.

## CUDA

CUDA is NVIDIA's GPU programming platform. It exposes:

- kernels
- threads
- blocks
- grids
- memory hierarchy
- streams
- events
- libraries such as cuBLAS, cuDNN, NCCL

CUDA is the most direct way to program NVIDIA GPUs. It is also the most demanding. You must manage low-level details such as indexing, memory access, synchronization, and resource usage.

Official docs: https://docs.nvidia.com/cuda/cuda-c-programming-guide/

## CUDA Libraries

Many high-performance AI operations use NVIDIA libraries:

- cuBLAS for dense linear algebra
- cuDNN for neural network primitives
- NCCL for multi-GPU communication
- CUTLASS for templated CUDA matrix multiplication kernels

Before writing a custom CUDA kernel, ask:

```text
Does a tuned library already solve this?
```

Often the answer is yes.

## Triton

Triton lets you write custom GPU kernels in Python-like syntax. It is especially useful for:

- custom fused operations
- experimental kernels
- shape-specialized kernels
- learning GPU programming concepts
- avoiding full CUDA C++ complexity

Triton still requires GPU thinking:

- program IDs
- block sizes
- masks
- memory coalescing
- tiling
- benchmarking

Official docs: https://triton-lang.org/main/index.html

## A Triton-Style Mental Model

Instead of thinking one scalar per thread, Triton often encourages thinking in blocks:

```text
program instance handles a block of elements
load a vector of offsets
apply a mask
compute
store
```

This maps well to vectorized GPU work and makes simple fused kernels approachable.

## TensorRT

TensorRT optimizes trained models for NVIDIA inference.

It can:

- fuse layers
- choose optimized kernels
- use lower precision
- build hardware-specific execution engines
- optimize memory planning

Tradeoff:

- stronger inference performance
- less flexibility than eager framework execution
- engine build and deployment complexity

TensorRT docs: https://docs.nvidia.com/deeplearning/tensorrt/

## TensorRT-LLM

TensorRT-LLM specializes for LLM inference. It includes support for:

- paged KV cache
- in-flight batching
- quantization paths
- tensor parallelism
- pipeline parallelism
- optimized attention
- speculative decoding features in some releases

TensorRT-LLM docs: https://nvidia.github.io/TensorRT-LLM/

This is a production-oriented stack. Use it when the optimization payoff justifies the engineering cost.

## vLLM

vLLM is an LLM serving framework centered around high-throughput serving and PagedAttention.

Reference: https://arxiv.org/abs/2309.06180

It is useful when you want:

- continuous batching
- OpenAI-compatible serving
- paged KV cache
- good throughput on standard models

It is not a replacement for understanding performance. It is a stack that packages many performance decisions.

## When To Use What

Use PyTorch eager when:

- model code changes constantly
- debugging matters most
- performance is not the bottleneck yet

Use `torch.compile` when:

- model code is mostly stable
- graph breaks are manageable
- you want optimization without leaving PyTorch

Use Triton when:

- a specific operation is a bottleneck
- framework ops materialize too much memory
- you need a custom fused kernel
- CUDA C++ would be too heavy

Use CUDA when:

- you need maximum control
- libraries and Triton are insufficient
- you can afford low-level engineering

Use TensorRT or TensorRT-LLM when:

- deployment is NVIDIA-focused
- latency/throughput targets are strict
- the model path is stable enough to optimize
- production complexity is acceptable

Use vLLM when:

- you need a practical high-throughput LLM server
- paged KV and continuous batching matter
- model support fits your use case

## Practice

Read a simple vector-add CUDA or Triton kernel and identify:

- how each program/thread chooses its elements
- which values are loaded
- which values are stored
- where bounds checks happen
- whether memory access is coalesced
- what would make the kernel inefficient

## Project Checkpoint

Write a custom kernel reading report for an AI-related CUDA or Triton kernel.

Good targets:

- layer norm
- RMSNorm
- softmax
- rotary embedding
- fused activation
- attention kernel
- quantized matmul

Report:

- operation implemented
- tensor shapes
- dtype assumptions
- memory access pattern
- parallelization strategy
- fusion opportunities
- why the kernel exists instead of naive framework ops
- limitations and assumptions
