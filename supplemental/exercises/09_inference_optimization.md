# Exercise 9: Inference Optimization

This exercise turns transformer knowledge into serving knowledge.

## Part A: decoding

1. Why is autoregressive generation sequential?
2. What is the difference between prefill and decode?
3. How does temperature affect sampling?
4. What is one risk of greedy decoding?

## Part B: KV cache

Use [exercises/code/09_kv_cache_starter.py](code/09_kv_cache_starter.py).

5. Implement a tiny cache that stores keys and values by layer.
6. Append a new token's key and value.
7. Verify the cached sequence length grows by one.
8. Explain the memory tradeoff of KV caching.

## Part C: batching

9. Why does batching improve throughput?
10. Why can batching increase latency?
11. What is padding waste?
12. Why is continuous batching useful for LLM serving?

## Part D: quantization and precision

13. What does quantization reduce?
14. Why can quantization hurt model quality?
15. Compare FP32, FP16, BF16, INT8, and 4-bit weight-only quantization at a high level.
16. What should you measure before claiming a quantized model is better?

## Part E: benchmarking

Use [exercises/code/10_benchmark_inference_starter.py](code/10_benchmark_inference_starter.py).

17. Measure tokens per second for a small model or simulated model.
18. Measure time to first token separately from total generation time.
19. Record batch size, sequence length, dtype, and device.
20. Explain why benchmark results without these details are incomplete.

Check [exercises/self_check.md](self_check.md) after finishing.
