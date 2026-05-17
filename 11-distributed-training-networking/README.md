# Module 11: Distributed Training and Networking

## Submodules

- [11.1 Networking Basics](01-networking-basics/README.md)
- [11.2 Serving Topologies](02-serving-topologies/README.md)
- [11.3 Distributed Training and Collectives](03-distributed-training-collectives/README.md)
- [11.4 Reliability and Backpressure](04-reliability-backpressure/README.md)

## Goal

Understand how AI systems communicate: model servers over networks, distributed training across GPUs, and infrastructure-level bottlenecks.

This module connects model math to real infrastructure:

```text
model computation
-> GPU memory movement
-> GPU-to-GPU communication
-> machine-to-machine communication
-> user-visible latency and reliability
```

At small scale, a model can look like a local function. At production or frontier-training scale, the model is a distributed system.

Key references:

- Megatron-LM tensor parallelism: https://arxiv.org/abs/1909.08053
- ZeRO optimizer state sharding: https://arxiv.org/abs/1910.02054
- GPipe pipeline parallelism: https://arxiv.org/abs/1811.06965
- NCCL documentation: https://docs.nvidia.com/deeplearning/nccl/
- Ring Attention: https://arxiv.org/abs/2310.01889

## Networking From First Principles

A network moves bytes between machines.

The core questions:

- What data is sent?
- How many bytes?
- How often?
- What latency is acceptable?
- What bandwidth is required?
- What happens when a request fails?
- What happens when a machine is slow?

## Basic Networking Concepts

Important terms:

- IP address: machine location on a network
- port: process-level endpoint
- DNS: name to address resolution
- TCP: reliable byte stream
- UDP: datagrams without TCP-style reliability
- TLS: encryption and identity layer
- HTTP: request-response application protocol
- HTTP/2: multiplexed streams over one connection
- WebSocket: long-lived bidirectional connection
- gRPC: RPC framework commonly using HTTP/2 and protobuf
- load balancer: distributes requests across backends

## AI Serving Network Path

A typical request path:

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

Every hop can add latency and failure modes.

## Streaming Responses

LLM applications often stream tokens.

Streaming improves perceived latency because users see output before generation is complete.

Useful concepts:

- chunked HTTP response
- server-sent events
- WebSockets
- backpressure
- client disconnect handling

## Distributed Training

When one GPU is not enough, work is split across devices.

Common strategies:

- data parallelism
- tensor parallelism
- pipeline parallelism
- sequence parallelism
- expert parallelism
- optimizer state sharding

The hard part is not only fitting the model. The hard part is keeping all devices busy while communicating the minimum necessary bytes at the right time.

## Data Parallelism

Data parallelism gives each worker a copy of the model and a different minibatch.

```text
worker 0: model copy + batch shard 0
worker 1: model copy + batch shard 1
worker 2: model copy + batch shard 2
worker 3: model copy + batch shard 3
```

Each worker computes gradients. Then gradients are averaged, usually with all-reduce.

Benefits:

- simple conceptually
- works well when the model fits on one device
- scales batch size

Costs:

- every worker stores full model parameters
- gradients must be synchronized
- large batch training changes optimization behavior

## Tensor Parallelism

Tensor parallelism splits tensor operations across devices.

Example:

```text
y = x @ W
```

If `W` is too large or compute-heavy for one GPU, split `W` across GPUs. Each GPU computes part of the result, then workers communicate to assemble or reduce outputs.

Tensor parallelism is common inside transformer layers because large matrix multiplications dominate compute.

Reference: https://arxiv.org/abs/1909.08053

## Pipeline Parallelism

Pipeline parallelism splits layers across devices.

```text
GPU 0: layers 0-7
GPU 1: layers 8-15
GPU 2: layers 16-23
GPU 3: layers 24-31
```

Microbatches flow through the pipeline. The challenge is pipeline bubbles: times when some GPUs are idle waiting for work.

Reference: https://arxiv.org/abs/1811.06965

## ZeRO and Optimizer Sharding

Training memory includes more than parameters:

- parameters
- gradients
- optimizer state
- activations
- temporary buffers

Adam keeps extra state, often two moment estimates per parameter. ZeRO shards optimizer state, gradients, and parameters across data-parallel workers depending on stage.

The idea:

```text
do not replicate every training state on every worker if it can be partitioned
```

Reference: https://arxiv.org/abs/1910.02054

## Collective Communication

Distributed training uses collective operations:

- all-reduce: combine values across workers and return result to all
- all-gather: gather shards from all workers
- reduce-scatter: reduce then scatter shards
- broadcast: send one worker's data to all

These operations are often implemented with libraries such as NCCL on NVIDIA systems.

## All-Reduce Example

Four workers have gradients:

```text
w0: [1, 2]
w1: [3, 4]
w2: [5, 6]
w3: [7, 8]
```

All-reduce sum produces:

```text
[16, 20]
```

Every worker receives `[16, 20]`. For gradient averaging, divide by 4:

```text
[4, 5]
```

All-reduce is a synchronization point. One slow worker can delay everyone.

## Reduce-Scatter and All-Gather

Reduce-scatter combines values and gives each worker a shard. All-gather collects shards from workers so everyone has the full tensor.

These operations appear in tensor parallelism, ZeRO-style sharding, and sequence-parallel implementations. They matter because the communication pattern determines whether distributed training scales.

## Sequence Parallelism and Ring Attention

Long context creates memory pressure. One strategy is to split the sequence dimension across devices and communicate attention information blockwise.

Ring Attention distributes long-sequence attention by passing blocks around a ring of devices.

Reference: https://arxiv.org/abs/2310.01889

The key idea:

```text
split sequence across devices
compute attention block by block
communicate needed blocks at each step
```

Context length growth pushes distributed systems design into the attention mechanism itself.

## Network Bottlenecks

Bottlenecks include:

- latency
- bandwidth
- packet loss
- congestion
- slow workers
- synchronization barriers
- cross-node communication
- checkpoint I/O

Distributed AI performance depends on compute and communication together.

## Latency, Bandwidth, and Topology

Latency is delay before data arrives. Bandwidth is bytes per second. Topology is how devices are connected.

Training on GPUs inside one node may use NVLink or PCIe. Training across nodes may use InfiniBand or Ethernet. The same all-reduce can have very different cost depending on topology.

Questions:

- Are GPUs connected by NVLink or PCIe?
- Is communication intra-node or inter-node?
- Does the network support RDMA?
- Is the job using the right NCCL topology?
- Are collectives overlapping with compute?

## Serving Topologies

Serving systems also distribute work:

- replicas for horizontal scaling
- tensor parallel workers for one large model
- pipeline parallel workers for one large model
- router plus GPU workers
- separate prefill and decode workers
- retrieval service plus model service
- tool services behind the model

The right topology depends on request mix. Long-context serving may separate prefill from decode. High-throughput chat may focus on continuous batching. Tool-heavy agents may spend more time waiting on external services than on model decode.

## Reliability

Production systems need:

- retries
- timeouts
- idempotency
- health checks
- circuit breakers
- graceful degradation
- observability
- capacity planning

Training systems need:

- checkpoint recovery
- failed worker handling
- reproducible data sharding
- consistent configuration

## Backpressure

Backpressure means overloaded downstream components signal upstream components to slow down or stop sending work.

Without backpressure:

```text
requests arrive faster than GPUs can process
queues grow
latency rises
clients retry
load rises further
system collapses
```

With backpressure:

```text
queue limit reached
server rejects or delays work
clients receive clear retry guidance
system protects active work
```

Backpressure is not a failure. It is a control mechanism.

## First-Principles Networking Questions

- What is the payload size?
- Is the path request-response or streaming?
- Is the bottleneck latency or bandwidth?
- Can requests be retried safely?
- Can work be batched?
- Does one slow worker block everyone?
- What happens during partial failure?
