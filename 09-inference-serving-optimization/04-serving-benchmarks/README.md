# 09.4 Serving Benchmarks

## Purpose

Inference benchmarks must measure user-visible behavior, system-visible behavior, and model quality. A benchmark that reports only tokens per second is incomplete. A benchmark that reports only answer quality is also incomplete. Serving is the combination.

A useful benchmark answers:

```text
For this model, hardware, workload, and quality requirement,
which serving path gives the best latency, throughput, memory, and cost?
```

## User-Visible Metrics

Track:

- time to first token, TTFT
- inter-token latency
- total latency
- p50 latency
- p95 latency
- p99 latency
- timeout rate
- streaming smoothness
- error rate

TTFT matters because users notice whether the system starts responding. Inter-token latency matters because users notice whether streaming feels smooth. Total latency matters for non-streamed calls, batch jobs, and workflows that need the complete answer.

## System-Visible Metrics

Track:

- prompt tokens per second
- output tokens per second
- requests per second
- active requests
- queue depth
- queue wait time
- GPU utilization
- GPU memory
- KV cache memory
- KV cache block usage
- cache hit rate for prefix caching
- tokens per dollar
- watts or energy per token, if available

System metrics explain why user metrics changed.

Example:

```text
TTFT worsened because long prefills saturated the scheduler.
Decode speed stayed stable.
KV memory was not the bottleneck.
```

That is a better conclusion than:

```text
Latency got worse.
```

## Quality Metrics

Optimization must preserve acceptable behavior.

For a chat or instruction model, quality checks may include:

- fixed prompt output comparison
- exact-match tasks
- multiple-choice tasks
- long-context retrieval
- summarization faithfulness
- code generation pass rate
- structured output validity
- tool-call success
- refusal/safety behavior
- human preference evaluation

For KV cache quantization, include long-context and attention-sensitive tests. A method can look fine on short casual prompts while failing on retrieval, code, tool use, or multi-step reasoning.

## Benchmark Context

Always report:

- model name and revision
- tokenizer
- hardware
- number of GPUs
- GPU memory
- driver and runtime versions
- framework and version
- dtype
- quantization method
- KV cache dtype or compression
- batch size or concurrency
- prompt length distribution
- output length distribution
- sampling settings
- maximum sequence length
- scheduling policy
- warmup procedure
- measurement window

If these are missing, the benchmark is hard to interpret and hard to reproduce.

## Workload Design

Use more than one workload.

### Short Chat

```text
prompt: 100-500 tokens
output: 50-300 tokens
```

Stresses interactive decode and scheduling.

### Long-Context Retrieval

```text
prompt: 16K-128K tokens
output: 50-500 tokens
```

Stresses prefill, KV memory, and attention over long context.

### Long Generation

```text
prompt: 500-2K tokens
output: 2K-8K tokens
```

Stresses decode, cache growth, and streaming stability.

### Structured Tool Use

```text
prompt: tool schema + task
output: JSON or tool call
```

Stresses exact formatting and reliability. Quantization that barely changes prose may still break structured outputs.

## Warmup and Synchronization

GPU benchmarks need warmup.

Warmup handles:

- kernel loading
- memory allocation
- graph capture
- compilation
- cache initialization
- autotuning

If timing PyTorch code directly, synchronize around measurements because GPU operations are asynchronous:

```text
synchronize
start timer
run workload
synchronize
stop timer
```

Server benchmarks should include a steady-state window after warmup, not only cold start.

## Tail Latency Under Load

Measure latency at several concurrency levels:

```text
1, 2, 4, 8, 16, 32, 64, ...
```

At low concurrency, the system may be underutilized. At high concurrency, latency may rise sharply because queues and KV memory pressure build.

Look for the saturation point:

```text
the point where adding load increases latency faster than throughput
```

This is often the practical capacity limit.

## Comparing Quantization

When comparing FP16 to quantized inference, report:

- memory change
- TTFT change
- decode tokens/sec change
- quality change
- failure examples
- calibration or preprocessing cost
- supported hardware
- whether KV cache is also quantized

For TurboQuant-style KV compression, include:

- cache bits per value or per channel
- metadata overhead
- compression ratio including overhead
- dequantization overhead
- long-context retrieval score
- attention-sensitive task score
- maximum context length enabled by memory savings

Do not report only nominal bit width. A 4-bit method with scale overhead may not be exactly 4 bits per value in practice.

## Comparing Frameworks

When comparing frameworks, hold constant:

- model
- tokenizer
- prompt set
- output length target
- sampling settings
- hardware
- dtype
- quantization

If one framework uses FP16 and another uses INT4, you are comparing both framework and numeric representation. That may be a valid product comparison, but it is not an isolated framework comparison.

## Cost Per Token

Cost per generated token is often more useful than raw throughput.

Roughly:

```text
cost_per_output_token =
  infrastructure_cost_per_second / output_tokens_per_second
```

But a complete cost model may include:

- GPU rental or amortization
- CPU and memory
- networking
- storage
- engineering operations
- failed requests
- retries
- idle capacity for peak traffic

For production systems, the cheapest setup at average load may be unacceptable if it fails at peak load.

## Correctness Gates

Before claiming an optimization is acceptable, define gates:

```text
Latency:
  p95 TTFT must improve by at least 20 percent.

Throughput:
  output tokens/sec must improve by at least 30 percent.

Quality:
  benchmark score must drop by no more than 0.5 points.
  structured output validity must remain above 99 percent.
  long-context retrieval must not regress.

Reliability:
  timeout rate must not increase.
```

The exact gates depend on the product. The important part is deciding before looking at results.

## Benchmark Report Template

Use this structure:

```text
Question:
  What are we comparing?

Hypothesis:
  Why might one path be better?

Setup:
  Model, hardware, framework, dtype, quantization, workload.

Quality gates:
  What must not regress?

Metrics:
  TTFT, TPOT, total latency, throughput, memory, cost.

Results:
  Tables and plots.

Failure cases:
  Where did the optimized path break or regress?

Decision:
  Adopt, reject, or investigate further.
```

## Practice

Design a benchmark for two inference paths with the same prompts:

1. FP16 baseline
2. KV-cache-quantized path

Include:

- short prompts
- long prompts
- long outputs
- structured outputs
- fixed-seed deterministic tests
- quality metrics
- p50/p95/p99 latency
- KV memory measurements

## Project Checkpoint

Benchmark your toy server under different concurrency levels.

Report:

- p50/p95/p99 TTFT
- p50/p95/p99 total latency
- output tokens per second
- queue wait time
- active request count
- simulated KV memory
- dropped or timed-out requests
- the point where the system saturates
