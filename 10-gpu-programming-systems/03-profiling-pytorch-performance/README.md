# 10.3 Profiling PyTorch Performance

## Purpose

Profiling tells you where time goes. Without profiling, performance work becomes superstition.

The goal is not to memorize profiler tools. The goal is to learn a disciplined loop:

```text
measure -> form hypothesis -> change one thing -> remeasure -> explain result
```

PyTorch profiler reference: https://pytorch.org/docs/stable/profiler.html

## GPU Timing Is Asynchronous

GPU operations are usually asynchronous with respect to Python. This means Python can enqueue work and continue before the GPU has finished.

Wrong timing pattern:

```python
start = time.time()
y = x @ w
end = time.time()
```

This may measure enqueue time, not execution time.

Better pattern:

```python
torch.cuda.synchronize()
start = time.time()
y = x @ w
torch.cuda.synchronize()
end = time.time()
```

Synchronize only for measurement. Excess synchronization in real code can hurt performance.

## Warmup

Warmup matters because early iterations can include:

- CUDA context initialization
- memory allocation
- kernel loading
- autotuning
- compilation
- cache effects

A benchmark should run warmup iterations before recording measurements.

## What To Look For

Inspect:

- top operations by GPU time
- top operations by CPU time
- many tiny kernels
- CPU-GPU synchronization
- memory allocation
- host-to-device transfers
- device-to-host transfers
- low GPU utilization
- unexpected dtype
- unexpected device placement
- non-contiguous tensor copies
- data loader stalls
- communication operations

The important question:

```text
Is the GPU busy doing useful work?
```

## Common Synchronization Traps

These can force CPU to wait for GPU:

- `.item()` on a GPU tensor
- printing a GPU tensor
- converting GPU tensor to NumPy
- explicit `torch.cuda.synchronize()`
- some memory statistics calls
- data-dependent Python control flow using GPU values

One `.item()` inside a training loop can serialize work and distort performance.

## Memory Allocation

Frequent allocation can hurt performance. PyTorch uses a caching allocator, but allocation patterns still matter.

Watch for:

- creating new tensors inside tight loops
- shape changes that prevent reuse
- unnecessary clones
- hidden contiguous copies
- moving tensors repeatedly between CPU and GPU

Sometimes preallocating buffers or restructuring code helps.

## Dtype and Tensor Cores

Benchmark dtypes:

- fp32
- tf32, if applicable
- fp16
- bf16
- fp8, if your stack supports it

On NVIDIA GPUs, matrix operations may use tensor cores only for certain dtypes and shapes. A dtype change can produce large speed differences.

Always check correctness when changing dtype.

## Shape Sensitivity

Performance depends on shape.

Benchmarking one shape is not enough. For LLMs, test shapes that resemble:

- short prefill
- long prefill
- single-token decode
- small batch
- large batch
- common sequence lengths
- worst-case sequence lengths

A kernel that is great for prefill may be poor for decode.

## PyTorch Profiler Workflow

Basic workflow:

1. Create a minimal reproducible workload.
2. Warm up.
3. Run profiler for a small number of steps.
4. Sort by CUDA time.
5. Inspect CPU time for launch or data-loading bottlenecks.
6. Inspect memory.
7. Form one hypothesis.
8. Change one thing.
9. Rerun.

Do not profile the entire application first if a small benchmark can isolate the issue.

## Nsight Systems Versus Nsight Compute

Nsight Systems answers:

```text
What is happening over time across CPU, GPU, kernels, and communication?
```

Use it for:

- timeline
- launch gaps
- CPU stalls
- stream overlap
- communication overlap
- end-to-end profiling

Nsight Compute answers:

```text
How did one kernel use the GPU?
```

Use it for:

- memory throughput
- occupancy
- register usage
- shared memory usage
- warp stalls
- tensor-core utilization

Use the right tool for the question.

## Benchmark Report Fields

Every performance report should include:

- GPU model
- CPU model, if relevant
- driver/runtime versions
- PyTorch version
- CUDA version
- dtype
- tensor shapes
- batch size
- sequence length
- warmup iterations
- measured iterations
- synchronization method
- mean, median, p95
- correctness check

Without these, results are hard to interpret.

## Practice

Benchmark the same matrix multiplication across:

- several shapes
- fp32
- fp16 or bf16, if available
- eager PyTorch
- compiled PyTorch, if available

Include assertions that outputs are close enough when comparing dtypes.

## Project Checkpoint

Create a PyTorch performance lab report with:

- hardware/software report
- benchmark code
- warmup method
- synchronization method
- result table
- profiler screenshot or exported table, if possible
- bottleneck hypothesis
- one optimization attempt
- correctness check
