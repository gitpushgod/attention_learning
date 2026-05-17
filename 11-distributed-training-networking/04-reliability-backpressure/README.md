# 11.4 Reliability and Backpressure

## Purpose

Networked AI systems fail partially. Reliability design decides how gracefully they fail.

## Reliability Terms

- timeout: maximum wait
- retry: repeat failed work
- idempotency: safe repeated operation
- backpressure: slow intake when downstream is overloaded
- circuit breaker: stop calling failing dependency
- health check: signal service availability

## Retry Risk

Retries can make outages worse by increasing load.

Use timeouts, jitter, and limits.

## Streaming Failures

Streaming systems must handle:

- client disconnects
- partial responses
- worker failure
- slow clients
- cancellation

## Practice

Explain what should happen if a client disconnects during generation.

## Project Checkpoint

Add timeouts and simulated worker failure to your serving simulator.
