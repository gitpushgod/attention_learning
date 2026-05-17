# 12.2 Observability and Monitoring

## Purpose

You cannot operate what you cannot observe.

## Metrics

Track:

- request count
- error rate
- p50/p95/p99 latency
- queue depth
- time to first token
- tokens per second
- GPU memory
- model version
- prompt length
- output length

## Logs and Traces

Logs explain events. Traces explain request paths.

Be careful: logs can contain sensitive data.

## Alerts

Alert on user-impacting symptoms:

- high error rate
- high latency
- queue saturation
- worker failure
- cost spikes

## Practice

Design a dashboard for an LLM service.

## Project Checkpoint

Write an observability plan for your inference server.
