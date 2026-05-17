# Module 10: GPU Programming and AI Systems

## Submodules

- [10.1 GPU Execution Model](01-gpu-execution-model/README.md)
- [10.2 Memory and Kernels](02-memory-and-kernels/README.md)
- [10.3 Profiling PyTorch Performance](03-profiling-pytorch-performance/README.md)
- [10.4 CUDA, Triton, and TensorRT](04-cuda-triton-tensorrt/README.md)

## Goal

Build the mental model needed to reason about GPU performance, PyTorch bottlenecks, custom AI kernels, and the hardware constraints behind LLM training and inference.

You do not need to become a CUDA expert before building useful AI systems. But you do need a working model of why some operations are fast, why others are slow, and why the same math can run at radically different speeds depending on memory layout, dtype, fusion, and batching.

Official references:

- CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- CUDA C++ Best Practices Guide: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- Triton documentation: https://triton-lang.org/main/index.html
- Roofline model paper: https://crd.lbl.gov/assets/pubs_presos/roofline-paper.pdf

## Why GPUs Are Fast

GPUs are throughput machines. They are designed to run many similar operations over large arrays. A CPU is optimized for low-latency execution of complex control flow. A GPU is optimized for massive parallel throughput.

GPUs are strongest when:

- work is regular
- many independent elements can be processed
- memory access is coalesced
- arithmetic intensity is high
- CPU-GPU transfers are minimized
- kernels are large enough to amortize launch overhead
- computation can use tensor cores or other matrix hardware

GPUs are weaker when:

- the workload is tiny
- every element branches differently
- memory access is random
- the CPU repeatedly waits for the GPU
- operations launch many tiny kernels
- data is constantly copied between host and device

The most important mindset shift:

```text
Fast GPU programs are not just programs with lots of math.
They are programs that keep thousands of execution lanes fed with useful work.
```

## The CUDA Mental Model

Key terms:

- host: CPU side
- device: GPU side
- kernel: GPU function launched over many threads
- thread: one execution lane
- block: group of threads
- grid: collection of blocks
- warp: group of threads scheduled together, commonly 32 threads on NVIDIA GPUs
- global memory: large device memory
- shared memory: fast memory shared by threads in a block
- register: fastest per-thread storage
- stream: ordered queue of GPU operations
- SM: streaming multiprocessor, the hardware unit that schedules and executes blocks

A kernel launch describes a grid:

```text
grid
  block 0
    threads
  block 1
    threads
  ...
```

The hardware schedules blocks onto SMs. Inside blocks, threads are grouped into warps. Warps execute instructions in a SIMT style: single instruction, multiple threads.

## Vector Addition Example

For vector addition:

```text
c[i] = a[i] + b[i]
```

The natural GPU mapping is:

```text
one thread computes one output element
```

Pseudocode:

```text
i = blockIdx.x * blockDim.x + threadIdx.x
if i < n:
    c[i] = a[i] + b[i]
```

This example is simple, but it teaches the basic pattern:

- compute a global element index
- guard against out-of-bounds
- load inputs from global memory
- do work
- store output

For vector addition, the operation is memory-bound. Each element requires two loads, one store, and only one addition. The GPU spends more time moving bytes than doing arithmetic.

## Memory Hierarchy

Performance often depends more on memory than arithmetic.

Approximate hierarchy:

```text
registers: fastest, per thread
shared memory: fast, per block
L1/L2 cache: hardware-managed
global memory / HBM: large, slower
host memory: CPU memory, much slower to access from GPU
disk/network: far slower
```

Ask:

- How many bytes are loaded?
- How many bytes are stored?
- Are accesses coalesced?
- Is data reused?
- Are intermediate tensors materialized?
- Is the operation memory-bound or compute-bound?
- Does the kernel spill registers to local memory?
- Does shared memory have bank conflicts?

## Coalescing

Global memory access is efficient when neighboring threads in a warp access neighboring memory addresses.

Good:

```text
thread 0 -> x[0]
thread 1 -> x[1]
thread 2 -> x[2]
...
```

Bad:

```text
thread 0 -> x[0]
thread 1 -> x[1024]
thread 2 -> x[2048]
...
```

The CUDA Best Practices Guide emphasizes coalesced global memory access as a key performance concern.

## Arithmetic Intensity and Roofline Thinking

Arithmetic intensity:

```text
operations / bytes moved
```

Low arithmetic intensity:

- elementwise add
- ReLU
- dropout
- simple masking

High arithmetic intensity:

- matrix multiplication
- convolution
- attention prefill under some shapes

The roofline model says performance is limited by either compute throughput or memory bandwidth. If an operation has low arithmetic intensity, making the arithmetic faster may not help. You need to reduce memory movement, fuse operations, or reuse data.

Reference: https://crd.lbl.gov/assets/pubs_presos/roofline-paper.pdf

## Why Matrix Multiplication Is Special

Matrix multiplication does many operations per loaded value when tiled well.

For:

```text
C = A @ B
```

each tile of `A` and `B` can be reused to compute many output elements. This reuse creates high arithmetic intensity and makes GEMM a good fit for GPUs and tensor cores.

LLMs are full of matrix multiplications:

- Q/K/V projections
- attention output projection
- MLP up projection
- MLP down projection
- language modeling head
- LoRA adapter projections

This is why modern accelerators are built around fast matrix multiply units.

## Kernel Fusion

Fusing operations can reduce:

- memory reads
- memory writes
- kernel launches
- synchronization points

Example:

```text
separate:
  x -> add bias -> write intermediate
  read intermediate -> GELU -> write output

fused:
  read x and bias -> add + GELU -> write output
```

The fused version does the same math but moves less data.

LLM inference frameworks use fusion heavily:

- bias + activation
- RMSNorm
- rotary embedding application
- attention softmax paths
- quantized matmul + dequantization
- sampling kernels

## Tensor Cores and Dtypes

Tensor cores accelerate matrix operations for supported dtypes. Depending on hardware generation, common accelerated formats include:

- FP16
- BF16
- TF32
- FP8
- INT8
- INT4 paths through specialized kernels

Using the wrong dtype or shape can prevent tensor-core use. That is why benchmark reports must include dtype and shapes.

## PyTorch Performance Traps

Common traps:

- tensors accidentally on CPU
- frequent `.item()` calls causing synchronization
- printing GPU tensors inside timed code
- many small kernels
- hidden dtype conversions
- non-contiguous tensors causing copies
- data loader bottlenecks
- host-to-device transfers in the training loop
- missing warmup
- timing asynchronous GPU work without synchronization

If performance is poor, do not guess. Profile.

## AI Kernel Targets

Important operations:

- matrix multiplication
- layer norm
- RMSNorm
- softmax
- attention
- rotary embeddings
- embedding lookup
- sampling
- quantized matrix multiplication
- all-reduce communication
- reduce-scatter and all-gather

The best kernel depends on shape. A kernel that is excellent for long prefill may not be excellent for single-token decode.

## Triton

Triton lets you write custom GPU kernels in Python-like code. It is useful for learning and for production custom kernels when framework primitives are not enough.

Triton makes GPU programming more accessible, but it does not remove the need to understand:

- tiling
- memory coalescing
- program IDs
- block sizes
- masks
- register pressure
- benchmarking

Official docs: https://triton-lang.org/main/index.html

## TensorRT and TensorRT-LLM

TensorRT optimizes trained models for NVIDIA inference. TensorRT-LLM adds LLM-specific optimizations such as paged KV cache, in-flight batching, and optimized attention paths.

TensorRT-style deployment trades flexibility for optimized execution. It is not usually the first tool for daily research code, but it can matter for production latency and throughput.

TensorRT-LLM docs: https://nvidia.github.io/TensorRT-LLM/

## Profiling Tools

Tools and signals:

- PyTorch profiler
- Nsight Systems
- Nsight Compute
- kernel timeline
- memory bandwidth
- occupancy
- launch overhead
- CPU synchronization
- device utilization
- tensor-core utilization
- HBM throughput

Profiling answers where time goes. It does not automatically tell you what design is best. You still need a hypothesis.

## First-Principles Performance Questions

- What are the tensor shapes?
- What is the dtype?
- How much memory moves?
- How many FLOPs happen?
- Does the operation reuse data?
- Is it memory-bound or compute-bound?
- Is the GPU waiting on CPU?
- Is the workload too small?
- Are kernels fused?
- Are memory accesses coalesced?
- Does communication dominate compute?
- Does the optimized path preserve outputs?

## What You Should Be Able To Do After This Module

You should be able to:

- explain grid, block, thread, warp, SM, stream, global memory, shared memory, and registers
- estimate bytes moved for simple tensor operations
- distinguish memory-bound and compute-bound operations
- explain why GEMM is central to LLM performance
- identify common PyTorch synchronization mistakes
- run a basic benchmark with warmup and synchronization
- read a simple CUDA or Triton kernel
- explain why kernel fusion helps
- choose when PyTorch, Triton, CUDA, TensorRT, or TensorRT-LLM is appropriate
