# Module 13 Projects

## Project 13.1: End-to-End Tiny LLM System

Build the complete system:

- tokenizer
- dataset builder
- transformer model
- training loop
- validation loop
- checkpointing
- generation
- inference API
- benchmark script
- evaluation harness

Deliverables:

- code
- tests
- README
- architecture diagram
- benchmark table
- failure-mode review
- dataset card
- model shape table
- source section citing relevant papers/docs
- production readiness checklist

Add tests and assertions for:

- tokenizer round trips
- dataset split has no duplicate IDs across splits
- model output shape matches expected logits shape
- loss is finite during training
- inference endpoint returns structured errors for invalid requests

## Project 13.2: NVIDIA-Oriented Performance Portfolio

Build a performance-focused project.

Compare at least three implementation modes:

- naive PyTorch
- optimized PyTorch or compiled path
- framework or custom-kernel path when available

Deliverables:

- hardware report
- profiler screenshots or summaries
- correctness comparison
- latency/throughput table
- bottleneck analysis
- next optimization plan
- roofline-style estimate
- source notes from CUDA, Triton, TensorRT, or FlashAttention materials

## Project 13.3: Distributed AI Service Simulator

Build a local simulation of a production model service.

Include:

- load balancer
- multiple model workers
- queueing
- streaming responses
- request timeouts
- retries
- metrics

Deliverables:

- architecture diagram
- experiment script
- latency results
- failure-mode report
- p50/p95/p99 latency
- backpressure policy
- retry and timeout policy
- capacity limit explanation

## Project 13.4: Final Written Defense

Write a technical document defending your capstone.

Answer:

- What did you build?
- Why did you build it this way?
- What are the core tensor shapes?
- What is the training objective?
- What is the inference path?
- What are the bottlenecks?
- What did benchmarks show?
- What would you improve with more time?

Also include:

- Which sources shaped your design?
- Which assumptions are weakest?
- What would break at 10x traffic?
- What would break at 10x context length?
- What would break under adversarial inputs?
- What monitoring would catch those failures?

## Project 13.5: Course-to-Capstone Traceability Matrix

Create a table mapping every major module to capstone evidence.

Example:

```text
module | concept | capstone evidence | file/link
03     | autograd/training loop | training script and loss curve | ...
04     | data/tokenization | dataset card and tokenizer tests | ...
06     | transformer block | model implementation shape table | ...
09     | inference/KV cache | inference benchmark and cache discussion | ...
10     | GPU systems | profiler report or roofline estimate | ...
12     | production readiness | eval harness and launch checklist | ...
```

The point is to prove that the capstone is not isolated work. It should synthesize the course.
