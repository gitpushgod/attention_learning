# 11.2 Serving Topologies

## Purpose

Production inference usually has multiple components between user and GPU.

## Typical Path

```text
client
-> DNS
-> load balancer
-> API gateway
-> model service
-> scheduler/queue
-> GPU worker
-> streamed response
```

## Load Balancing

Load balancers distribute traffic.

Strategies include:

- round-robin
- least connections
- least pending work
- consistent hashing

## Queues and Schedulers

Schedulers decide which requests are batched and when they run.

Scheduling affects latency, throughput, and fairness.

## Practice

Draw a request path and label where latency can accumulate.

## Project Checkpoint

Build a local simulator with two workers and one simple load balancer.
