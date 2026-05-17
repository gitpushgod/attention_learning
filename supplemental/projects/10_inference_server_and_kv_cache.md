# Project 10: Inference Server and KV Cache

## Goal

Understand model serving by building a tiny inference service and KV-cache simulator.

## Tasks

1. Build a `/health` endpoint.
2. Build a `/generate` endpoint.
3. Simulate prefill and decode phases.
4. Add per-token streaming if possible.
5. Implement a toy KV cache.
6. Measure time to first token and total latency.
7. Compare cached vs uncached decode estimates.

## Deliverables

- server code
- request/response schema
- benchmark script
- KV-cache memory estimate
- latency table
- failure-mode notes

See also [09-inference-serving-optimization/projects.md](../../09-inference-serving-optimization/projects.md).
