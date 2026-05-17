# 10.2 Memory and Kernels

## Purpose

Many AI operations are limited by memory movement, not raw arithmetic. To optimize GPU code, you need to ask where bytes move, how often they move, and whether data is reused.

Official reference: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/

## Memory Hierarchy

GPU memory is not one thing.

```text
registers:
  fastest, private to a thread

shared memory:
  fast, shared by threads in a block

L1/L2 cache:
  hardware-managed reuse

global memory / HBM:
  large, accessible by all threads, much slower than registers/shared memory

host memory:
  CPU memory, expensive to move to and from the GPU
```

The fastest value is the one you already have in a register. The next best value is one nearby threads can reuse from shared memory. The worst common pattern is repeatedly loading the same value from global memory when it could have been reused.

## Coalesced Access

Global memory access is efficient when adjacent threads access adjacent addresses.

Good:

```text
thread 0 reads x[0]
thread 1 reads x[1]
thread 2 reads x[2]
...
```

Bad:

```text
thread 0 reads x[0]
thread 1 reads x[1024]
thread 2 reads x[2048]
...
```

Bad access patterns require more memory transactions. They waste bandwidth.

## Arithmetic Intensity

Arithmetic intensity:

```text
operations / bytes moved
```

Elementwise ReLU on fp16:

```text
read x:  2 bytes
write y: 2 bytes
work:    one comparison/select
```

Very little math per byte. This is memory-bound.

Matrix multiplication has much higher arithmetic intensity because each tile of input data can be reused for many multiply-add operations.

## Roofline Thinking

The roofline model says performance is limited by:

- compute throughput, if arithmetic intensity is high
- memory bandwidth, if arithmetic intensity is low

Reference: https://crd.lbl.gov/assets/pubs_presos/roofline-paper.pdf

Practical question:

```text
If I made the arithmetic infinitely fast, would this still be slow because of memory?
```

If yes, reduce memory movement.

## Worked Example: `y = relu(x + bias)`

Assume:

```text
x:    fp16 tensor with N elements
bias: fp16 tensor broadcast over last dimension
y:    fp16 output with N elements
```

Naive separate operations:

```text
tmp = x + bias
y = relu(tmp)
```

Approximate memory movement:

```text
read x:      2N bytes
read bias:   roughly 2N bytes if not cached/reused well
write tmp:   2N bytes
read tmp:    2N bytes
write y:     2N bytes
```

Fused:

```text
y = relu(x + bias)
```

Approximate:

```text
read x:     2N bytes
read bias:  reused depending on layout
write y:    2N bytes
```

The fused path avoids writing and rereading `tmp`.

## Materialization

Materialization means writing an intermediate result to memory.

Some intermediate tensors are necessary. Others exist only because operations were expressed separately.

Example:

```text
scores = q @ k.T
masked = scores + mask
probs = softmax(masked)
out = probs @ v
```

Naively, this materializes large attention matrices. FlashAttention-style kernels avoid materializing the full matrix in global memory by tiling the computation.

## Shared Memory and Tiling

Tiling loads a small block of data into fast memory and reuses it.

For matrix multiplication:

```text
load tile of A
load tile of B
compute tile of C
repeat
```

The goal is to reuse each loaded value for many operations before evicting it.

Tiling is why matrix multiplication can be fast. It is also why writing high-performance kernels is harder than writing the mathematical formula.

## Registers and Spilling

Registers are fastest, but limited. If a kernel uses too many registers, the compiler may spill values to local memory. Local memory is not local in the intuitive sense; it often lives in global memory and is much slower than registers.

Symptoms of register pressure:

- low occupancy
- local memory traffic
- worse-than-expected performance

Profilers can show register usage and spills.

## Fusion

Fusing operations can avoid:

- writing intermediates
- reading intermediates
- extra kernel launches
- extra synchronization points

Fusion is most valuable for memory-bound operations. Fusing two compute-heavy GEMMs is usually not the point; fusing cheap operations around GEMMs often is.

## Kernel Launch Overhead

Each kernel launch has overhead. For large kernels, this overhead is small relative to work. For tiny kernels, overhead dominates.

This is why:

- many small tensor operations can be slow
- Python loops over GPU ops are often slow
- compilers and custom kernels can help

## Practice

Estimate bytes read and written for:

```text
y = relu(x + bias)
```

Do it twice:

1. separate add and ReLU
2. fused add+ReLU

Assume fp16 and `N = 1,000,000`.

Then answer:

- Which path moves fewer bytes?
- Which path launches fewer kernels?
- Why might actual results differ from your estimate?

## Project Checkpoint

Write a roofline-style estimate for one operation:

- elementwise activation
- layer norm
- matrix multiplication
- attention softmax
- embedding lookup

Include:

- tensor shapes
- dtype
- approximate FLOPs
- approximate bytes moved
- arithmetic intensity
- expected bottleneck
- measured result, if possible
