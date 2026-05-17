# Module 11 Exercises

## Networking Basics

1. Explain the difference between IP address and port.
2. Explain DNS in one paragraph.
3. Explain TCP vs UDP.
4. Explain why TLS matters.
5. Explain HTTP request-response.
6. Explain why HTTP/2 is useful for multiplexed streams.
7. Explain what a load balancer does.

## AI Serving Path

1. Draw the path from user request to GPU worker.
2. Label where queueing can occur.
3. Label where retries can occur.
4. Label where streaming starts.
5. Explain how a client disconnect should be handled.

## Latency and Bandwidth

1. Define latency.
2. Define bandwidth.
3. Give an example where latency dominates.
4. Give an example where bandwidth dominates.
5. Explain why sending a large prompt has a different profile than generating many tokens.

## Distributed Training

1. Explain data parallelism.
2. Explain tensor parallelism.
3. Explain pipeline parallelism.
4. Explain all-reduce.
5. Explain why gradient synchronization can become a bottleneck.
6. Explain why one slow worker can reduce throughput.

## Reliability

1. Define timeout, retry, idempotency, and backpressure.
2. Explain why retries can make an outage worse.
3. Explain why streaming APIs need disconnect handling.
4. Explain why model servers need health checks.

## Hands-On

1. Write a tiny HTTP server with `/health`.
2. Add an endpoint that sleeps for a configurable duration.
3. Measure request latency.
4. Send multiple concurrent requests.
5. Explain what happened.
