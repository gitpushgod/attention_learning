# Module 10 Exercises

## GPU Concepts

1. Define kernel, thread, block, grid, warp, stream, global memory, shared memory, and register.
2. Explain why GPU launch overhead matters for tiny operations.
3. Explain why copying tensors from GPU to CPU inside a loop is slow.
4. Explain why GPUs prefer regular control flow.

## Memory and Compute

1. Estimate bytes read and written for `y = x + bias`.
2. Estimate bytes read and written for a matrix multiply.
3. Explain arithmetic intensity.
4. Explain why matrix multiplication is often easier to accelerate than many small elementwise operations.

## PyTorch Profiling

1. Profile a small PyTorch model on CPU.
2. Profile the same model on GPU if available.
3. Identify the top operations by time.
4. Look for CPU-GPU synchronization points.
5. Record tensor shapes.

## Triton or CUDA Reading

If you have GPU tooling:

1. Read a simple vector-add Triton or CUDA kernel.
2. Identify program IDs or thread indices.
3. Identify memory loads and stores.
4. Explain how work is divided.

If you do not have GPU tooling:

1. Write pseudocode for a vector-add kernel.
2. Explain how each output element can be computed independently.
