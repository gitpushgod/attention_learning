# 10.1 GPU Execution Model

## Purpose

GPUs are throughput machines. Understanding their execution model helps explain why tensor programs can be fast, why small operations can be slow, and why GPU programming is mostly about exposing parallel work while controlling memory movement.

Official reference: https://docs.nvidia.com/cuda/cuda-c-programming-guide/

## Host and Device

The host is the CPU side. It launches work, prepares inputs, and coordinates the program.

The device is the GPU side. It executes kernels over many threads.

Typical flow:

```text
host allocates tensors
host copies or prepares data on device
host launches GPU kernel
device executes many threads
host may synchronize or launch more work
```

In PyTorch, you often hide this behind tensor operations:

```text
y = x @ w
```

but underneath, the framework launches GPU kernels.

## Kernels

A kernel is a function executed by many GPU threads.

For vector addition:

```text
c[i] = a[i] + b[i]
```

you might launch one thread per output element:

```text
i = blockIdx.x * blockDim.x + threadIdx.x
if i < n:
    c[i] = a[i] + b[i]
```

Every thread runs the same program, but each thread has a different index.

## Grid, Blocks, and Threads

CUDA organizes work as:

```text
grid
  block
    thread
```

The grid is the whole kernel launch. A block is a group of threads that can cooperate through shared memory and synchronization. A thread is one execution lane.

Example:

```text
n = 1000 elements
blockDim = 256 threads per block
gridDim = ceil(1000 / 256) = 4 blocks
```

The last block has extra threads, so the kernel uses an out-of-bounds guard:

```text
if i < n:
    ...
```

## Warps

Threads are scheduled in groups called warps. On NVIDIA GPUs, a warp is typically 32 threads.

Warps matter because:

- memory coalescing is considered at warp scale
- branch divergence happens within warps
- many performance limits are expressed in active warps
- warp-level primitives can communicate within a warp

If threads in a warp take different branches, the hardware may need to execute both paths with some threads inactive. This is called divergence.

Good:

```text
all threads in a warp take the same branch
```

Bad:

```text
half the warp takes one branch, half takes another
```

## Streaming Multiprocessors

An SM, or streaming multiprocessor, is the hardware unit that executes thread blocks. A GPU has many SMs. The scheduler assigns blocks to SMs when resources are available.

Resources that can limit how many blocks fit on an SM:

- registers per thread
- shared memory per block
- maximum threads per block
- maximum blocks per SM

The number of active warps on an SM affects the GPU's ability to hide latency.

## Latency Hiding

Global memory access is slow compared with arithmetic. GPUs hide latency by switching between warps.

If one warp waits for memory, another warp can run.

This works only if enough warps are ready. If a kernel has too little parallelism or uses too many resources per block, the GPU may not have enough active warps to hide latency.

## Occupancy

Occupancy is a measure of how many warps are active compared with the hardware maximum.

High occupancy can help hide latency, but occupancy is not the final goal. A kernel with lower occupancy but better data reuse can be faster.

Example tradeoff:

```text
more shared memory per block -> lower occupancy
but more data reuse -> faster kernel
```

Do not optimize occupancy blindly. Measure.

## Streams

A stream is an ordered queue of GPU work. Operations in the same stream run in order. Operations in different streams may overlap if dependencies and hardware resources allow.

Streams can overlap:

- data transfers
- computation
- independent kernels

But overlap is not automatic. It depends on hardware support, memory type, dependencies, and workload size.

## Why Tiny Workloads Are Slow

Launching a GPU kernel has overhead. If the work inside the kernel is tiny, launch overhead can dominate.

Bad pattern:

```text
launch one tiny kernel
launch another tiny kernel
launch another tiny kernel
...
```

Better:

```text
fuse work into fewer larger kernels
```

This is one reason frameworks and compilers fuse elementwise operations.

## Practice

Write pseudocode for assigning one GPU thread per output element in vector addition.

Then answer:

- What is the global thread index?
- Why do you need an out-of-bounds check?
- How many blocks do you need for 10,000 elements with 256 threads per block?
- Which memory does each thread read?
- Which memory does each thread write?

## Project Checkpoint

Create a diagram explaining:

- grid
- block
- thread
- warp
- SM
- stream

Then annotate how a vector-add kernel maps elements to threads.
