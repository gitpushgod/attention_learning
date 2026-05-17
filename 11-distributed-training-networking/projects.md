# Module 11 Projects

## Project 11.1: Model Service Network Simulator

Build a small service that simulates model inference.

Features:

- `/health`
- `/generate`
- configurable artificial prefill delay
- configurable per-token delay
- streaming or chunked response
- request ID logging

Deliverables:

- latency measurements
- time to first token
- total response time
- behavior under concurrent requests
- p50/p95/p99 latency
- assertions that request IDs are preserved in logs

## Project 11.2: Load Balancing Lab

Run two local backend services and one simple load balancer.

Compare:

- round-robin routing
- least-pending routing
- behavior when one backend is slow
- behavior when one backend fails

Deliverables:

- architecture diagram
- logs
- latency table
- failure-mode notes
- comparison of tail latency under a slow backend
- retry and timeout policy explanation

## Project 11.3: Collective Communication Explainer

Write a visual explanation of:

- all-reduce
- all-gather
- reduce-scatter
- broadcast

Use a toy example with four workers and small vectors.

Deliverables:

- diagrams or tables
- pseudocode
- explanation of bytes moved
- examples for all-reduce, all-gather, reduce-scatter, and broadcast
- explanation of where each appears in LLM training

## Project 11.4: Distributed Training Design Doc

Design a training run for a model too large for one GPU.

Include:

- model size
- number of GPUs
- memory estimate
- parallelism strategy
- expected communication bottlenecks
- checkpoint strategy
- failure recovery plan

## Project 11.5: Frontier Distributed Systems Reading Report

Pick one distributed LLM systems paper and explain it for an engineer.

Suggested sources:

- Megatron-LM: https://arxiv.org/abs/1909.08053
- ZeRO: https://arxiv.org/abs/1910.02054
- GPipe: https://arxiv.org/abs/1811.06965
- Ring Attention: https://arxiv.org/abs/2310.01889

Include:

- problem
- system design
- communication pattern
- memory tradeoff
- compute tradeoff
- what you would measure before adopting it
