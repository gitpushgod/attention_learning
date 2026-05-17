# Exercise 10: AI Systems and GPU Engineering

This exercise focuses on performance reasoning.

## Part A: GPU mental model

1. What is a kernel?
2. What is a warp?
3. Why is host-to-device transfer expensive?
4. Why do GPUs prefer large batches of similar work?

## Part B: memory movement

5. Why are elementwise operations often memory-bound?
6. Why is matrix multiplication usually more compute-friendly?
7. What is arithmetic intensity?
8. Why can fusing operations improve performance?

## Part C: profiling

9. What does GPU utilization measure?
10. Why can high utilization still hide poor performance?
11. What would too many tiny kernels suggest?
12. What would repeated CPU-GPU transfers suggest?

## Part D: distributed training

13. What is data parallelism?
14. What is tensor parallelism?
15. What is pipeline parallelism?
16. What does all-reduce do?

## Part E: NVIDIA-oriented tool map

17. What is CUDA used for?
18. What is NCCL used for?
19. What is TensorRT used for?
20. What is Triton useful for?

## Part F: benchmark design

21. Design a fair benchmark comparing two implementations of attention.
22. List the hardware, dtype, tensor shapes, warmup steps, and timing method.
23. Explain how you would avoid measuring setup cost instead of steady-state runtime.
24. Explain how you would report both speed and correctness.

Check [exercises/self_check.md](self_check.md) after finishing.
