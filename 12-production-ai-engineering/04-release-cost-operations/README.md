# 12.4 Release, Cost, and Operations

## Purpose

Production engineering includes rollout, rollback, cost, and support.

## Release Practices

- version models
- version prompts/configs
- canary rollouts
- feature flags
- rollback plan
- migration notes

## Cost Drivers

- GPU hours
- idle capacity
- long contexts
- output length
- inefficient batching
- repeated retrieval
- logging volume
- network transfer

## Operational Questions

Ask:

- who owns incidents?
- how is rollback triggered?
- what is the SLO?
- what happens under overload?
- how is cost tracked?

## Practice

Estimate cost per request from GPU hourly cost and throughput.

## Project Checkpoint

Write a production-readiness checklist for your capstone.
