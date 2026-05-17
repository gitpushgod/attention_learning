# Module 10 Projects

## Project 10.1: PyTorch Performance Lab

Benchmark:

- eager PyTorch
- `torch.compile` if available
- different dtypes
- different batch sizes
- different sequence lengths

Deliverables:

- benchmark script
- correctness check
- hardware/software report
- table of results
- interpretation of bottlenecks
- explicit warmup and synchronization
- assertions that compared outputs are close enough

## Project 10.2: Fused Operation Study

Compare separate operations vs a fused or compiled path.

Example:

```text
linear -> activation -> dropout
```

Measure:

- runtime
- memory use if available
- output correctness
- sensitivity to shape
- whether the fused path reduces kernel launches or memory movement
- whether the optimization changes numerical results

## Project 10.3: Custom Kernel Reading Report

Pick one open-source CUDA or Triton kernel related to AI.

Write:

- what operation it implements
- tensor shapes
- memory access pattern
- why it exists instead of using only naive framework ops
- what assumptions it makes
- how work is divided across programs, blocks, or threads
- what would make the kernel memory-bound or compute-bound

## Project 10.4: Roofline-Style Estimate

For one operation, estimate:

- FLOPs
- bytes moved
- arithmetic intensity
- whether you expect compute-bound or memory-bound behavior

Compare with measured behavior if possible.

## Project 10.5: GPU Systems Research Brief

Write a short research brief connecting one AI kernel or runtime optimization to hardware constraints.

Suggested topics:

- FlashAttention and memory traffic
- Triton fused kernels
- quantized matrix multiplication
- TensorRT-LLM paged KV cache
- NCCL all-reduce performance

Include:

- source link
- bottleneck addressed
- memory movement explanation
- expected speedup mechanism
- correctness risk
- benchmark plan
