# Module 9 Projects

These projects should produce code, measurements, and a short engineering report. Inference work is only persuasive when it includes the workload, hardware assumptions, quality checks, and latency/memory measurements.

## Project 9.1: Tiny Streaming Inference Server

Build a small HTTP service around a toy model or simulated model.

### Required Endpoints

Include:

- `POST /generate`
- `GET /health`
- `GET /metrics`

The generation endpoint should support:

- prompt
- max output tokens
- temperature
- top-k
- streaming on/off
- request ID

### Required Metrics

Record:

- queue wait time
- prefill time
- time to first token
- per-token decode time
- total latency
- output tokens
- simulated KV memory
- error or cancellation status

### Required Behavior

Include:

- request validation
- fixed-seed deterministic mode
- timeout handling
- client disconnect handling, if streaming
- basic admission control

Add tests and assertions for:

- invalid requests return a structured error
- fixed-seed mode returns repeatable output
- TTFT is recorded for every successful request
- disconnected requests release simulated KV memory
- active request count never exceeds the configured limit

### Deliverables

- server code
- request schema
- response schema
- streaming example
- metrics output
- fixed-seed test
- short report explaining bottlenecks

## Project 9.2: KV Cache Simulator

Simulate decoding with and without KV cache.

### Required Simulator Features

Include:

- model config: layers, kv heads, head dim, dtype
- prompt length
- generated token count
- batch size
- prefill phase
- decode phase
- append-only KV cache
- optional paged block allocator
- optional KV quantization bit width

### Required Outputs

Produce a table:

```text
sequence length | no-cache compute estimate | cached compute estimate | KV memory
```

Also produce:

- memory per token
- memory per request
- memory at concurrency 1, 8, 32, 128
- memory with fp16, int8, and 4-bit KV
- block waste for paged allocation

Add tests and assertions for:

- cache length after prefill equals prompt length
- cache length after decode equals prompt length plus generated tokens
- K and V shapes match at every layer
- memory estimates are non-negative
- quantized KV memory is less than fp16 KV memory when overhead is ignored

### Required Report

Explain:

- why KV cache reduces recomputation
- why KV cache increases memory
- why long context changes the serving bottleneck
- why GQA/MQA reduce cache size
- where quantization helps
- what quality risks quantization introduces

## Project 9.3: Continuous Batching Scheduler Simulation

Build a scheduler simulation for LLM serving.

### Request Model

Each request should have:

- arrival time
- prompt length
- output length
- priority
- maximum allowed latency
- simulated KV memory requirement

### Scheduler Features

Implement:

- queue
- prefill cost
- decode cost
- continuous batching
- maximum active requests
- maximum active KV memory
- request completion
- timeout or rejection

Add tests and assertions for:

- completed requests leave the active batch
- timed-out requests release KV memory
- queue wait time is never negative
- p95 latency is greater than or equal to p50 latency
- active KV memory never exceeds the configured maximum

### Required Experiments

Compare:

- static batching
- dynamic batching
- continuous batching
- continuous batching with admission control

Report:

- throughput
- p50/p95/p99 TTFT
- p50/p95/p99 total latency
- queue wait
- rejection rate
- average active KV memory
- peak active KV memory

### Required Analysis

Answer:

- Which policy has best throughput?
- Which policy has best tail latency?
- Where does the system saturate?
- How does KV memory limit concurrency?
- What policy would you deploy for interactive chat?

## Project 9.4: Inference Framework Comparison

Choose three inference frameworks and compare them.

Suggested options:

- PyTorch eager or compiled
- ONNX Runtime
- TensorRT
- TensorRT-LLM
- vLLM
- Triton Inference Server
- Hugging Face Text Generation Inference
- llama.cpp

### Required Comparison Fields

For each framework, report:

- target hardware
- model support
- batching model
- KV cache strategy
- quantization support
- distributed inference support
- deployment complexity
- observability story
- best use case
- limitations

### Required Scenarios

Choose a framework for:

1. research prototype changing daily
2. high-throughput public LLM API
3. strict-latency NVIDIA GPU deployment
4. local quantized laptop assistant
5. enterprise multi-model service

Explain each choice.

## Project 9.5: Quantization and TurboQuant Research Report

Write a research distillation on inference quantization, with a deep section on KV cache compression and TurboQuant.

### Required Sections

Include:

- weight quantization
- activation quantization
- KV cache quantization
- KIVI
- TurboQuant
- QJL
- PolarQuant
- vector search connection
- quality risks
- benchmark design

### TurboQuant Distillation

Explain:

- why high-dimensional vector compression matters
- why KV cache compression is an online problem
- why preserving inner products matters for attention
- how random rotations change the quantization problem
- why scalar quantizers can be useful after rotation
- what the residual QJL stage is trying to fix
- what claims the paper makes
- what you would test before production adoption

### Required Validation Plan

Design tests for:

- short chat
- long-context retrieval
- code generation
- tool calling
- structured JSON output
- mathematical reasoning
- multi-step agent traces

For each, specify:

- metric
- acceptable regression
- failure examples to inspect

References:

- https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- https://arxiv.org/abs/2504.19874
- https://arxiv.org/abs/2402.02750

## Project 9.6: Speculative Decoding Lab

Implement or simulate speculative decoding.

### Simulation Setup

Use:

- target model latency per token
- draft model latency per proposed token
- acceptance probability
- proposed tokens per draft step

Estimate speedup under different acceptance rates.

### Required Experiments

Vary:

- draft cost
- acceptance probability
- number of proposed tokens
- target verification cost
- batch size

### Required Report

Explain:

- why speculative decoding can reduce latency
- why acceptance rate matters
- why exact distribution preservation matters
- when the method is not worth using
- how it interacts with batching

Reference: https://proceedings.mlr.press/v202/leviathan23a.html

## Project 9.7: Full Serving Benchmark Report

Run or simulate a complete serving benchmark.

### Compare

At minimum:

1. baseline path
2. optimized path

The optimized path can be:

- quantization
- paged KV
- continuous batching
- speculative decoding
- compiled inference
- different framework

### Required Report

Use this structure:

```text
Question:
Hypothesis:
Setup:
Workloads:
Quality gates:
Latency results:
Throughput results:
Memory results:
Cost estimate:
Failure cases:
Decision:
```

The decision must be one of:

- adopt
- reject
- investigate further

Do not choose "adopt" unless quality gates pass.
