# Module 9 Exercises

These exercises are meant to make inference concrete. Show formulas, assumptions, and units. If you calculate memory, say whether you are using bytes, KiB, MiB, or GiB.

## Section A: Decoding

1. Explain prefill versus decode.
2. Write pseudocode for greedy decoding.
3. Add temperature sampling to the pseudocode.
4. Add top-k sampling to the pseudocode.
5. Explain how sampling changes output without changing model weights.
6. Explain why generating 100 tokens requires 100 sequential token decisions.
7. Explain why batching can improve throughput but not remove one request's autoregressive dependency.

## Section B: KV Cache Shapes

For:

```text
batch = 4
layers = 24
kv_heads = 8
sequence = 2048
head_dim = 128
dtype = fp16
```

Answer:

1. What is the K cache shape for one layer?
2. What is the V cache shape for one layer?
3. What is the total KV memory for one token?
4. What is the total KV memory for the full batch?
5. How does the answer change if dtype is int8?
6. How does the answer change if `kv_heads = 4`?

## Section C: KV Cache Growth

Assume one request has:

```text
prompt length = 4096
generated tokens = 512
KV bytes per token = 128 KiB
```

Calculate:

1. KV memory after prefill.
2. KV memory after 128 generated tokens.
3. KV memory after 512 generated tokens.
4. How many such requests fit in 40 GiB if only KV memory is considered?
5. Why is this an overestimate of real capacity?

## Section D: Contiguous Versus Paged KV

Suppose a system reserves space for `max_seq_len = 8192` tokens per request.

Active requests have current lengths:

```text
512, 1000, 2048, 7000
```

1. How many token slots are reserved in a contiguous max-length scheme?
2. How many token slots are actually used?
3. What fraction is wasted?
4. If paged blocks have size 16 tokens, how many blocks are needed?
5. What waste remains from partially filled blocks?

## Section E: Scheduling and Queues

Define:

- TTFT
- inter-token latency
- total latency
- queue wait
- throughput
- p95 latency

Then answer:

1. Why can average latency hide bad user experience?
2. Why can a large prefill request hurt streaming users?
3. What is admission control?
4. Why do retries make overload worse?
5. What metric would tell you the system is saturating?

## Section F: Continuous Batching Simulation

Create a timeline for requests:

```text
A arrives at t=0, needs 5 decode tokens
B arrives at t=1, needs 2 decode tokens
C arrives at t=2, needs 4 decode tokens
```

Assume one decode step happens per time unit and continuous batching can include all active requests.

Write the active batch at each step:

```text
t=0:
t=1:
t=2:
...
```

Then compare with static batching where A, B, and C cannot join or leave independently.

## Section G: Quantization

Answer:

1. What is the difference between weight quantization and KV cache quantization?
2. Why can KV cache quantization affect long-context quality?
3. Why does preserving inner products matter for keys?
4. Why might values need different quantization behavior than keys?
5. What overhead can make "4-bit" compression use more than 4 bits per value in practice?

## Section H: TurboQuant Distillation

Write a one-page explanation of TurboQuant for an engineer.

Include:

- what problem it targets
- why KV cache is a bottleneck
- what "online" quantization means
- why random rotations help
- why inner-product preservation matters
- what QJL contributes
- what claims still need workload validation

Use these references:

- https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- https://arxiv.org/abs/2504.19874

## Section I: Speculative Decoding

Explain speculative decoding with:

```text
draft model -> proposed tokens -> target model verification -> accept/reject
```

Answer:

1. Why can it be faster?
2. Why can it preserve the target distribution?
3. What makes a good draft model?
4. When might speculative decoding fail to help?
5. How would you benchmark it?

Reference: https://proceedings.mlr.press/v202/leviathan23a.html

## Section J: Benchmark Plan

Write a benchmark plan comparing:

1. FP16 baseline
2. weight-quantized model
3. KV-cache-quantized model

Include:

- model
- hardware
- framework
- prompt lengths
- output lengths
- concurrency levels
- sampling settings
- warmup
- correctness checks
- quality gates
- latency metrics
- throughput metrics
- memory metrics
- decision rule
