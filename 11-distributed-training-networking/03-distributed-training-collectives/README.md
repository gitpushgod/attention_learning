# 11.3 Distributed Training and Collectives

## Purpose

Large training jobs split work across devices and machines. Once work is split, devices must communicate. Collective operations are the standard communication building blocks.

If you understand all-reduce, all-gather, reduce-scatter, and broadcast, you can understand much of distributed training.

References:

- NCCL documentation: https://docs.nvidia.com/deeplearning/nccl/
- Megatron-LM: https://arxiv.org/abs/1909.08053
- ZeRO: https://arxiv.org/abs/1910.02054

## Parallelism Types

- data parallelism: split examples
- tensor parallelism: split tensor operations
- pipeline parallelism: split layers
- sequence parallelism: split sequence positions
- expert parallelism: split experts in mixture-of-experts models
- optimizer sharding: split optimizer state

Real frontier systems combine several forms. For example, a run might use data parallelism across groups, tensor parallelism inside each layer, pipeline parallelism across layer groups, and ZeRO-style sharding for optimizer states.

## Why Communication Matters

Suppose each GPU can compute its local work quickly, but every step requires exchanging many gigabytes. The job may become communication-bound.

The step time becomes:

```text
step time = compute time + exposed communication time + synchronization delays
```

Communication can sometimes overlap with compute. The exposed communication time is the part that remains on the critical path.

## All-Reduce

All-reduce combines tensors from all workers and returns the result to all workers.

Example with four workers:

```text
w0: [1, 2]
w1: [3, 4]
w2: [5, 6]
w3: [7, 8]
```

All-reduce sum:

```text
[16, 20]
```

Every worker receives:

```text
[16, 20]
```

For gradient averaging:

```text
[16, 20] / 4 = [4, 5]
```

Use cases:

- synchronize data-parallel gradients
- combine partial results
- average metrics across workers

## Ring All-Reduce Intuition

A ring all-reduce arranges workers in a ring. Each worker sends and receives chunks from neighbors. The operation has two phases:

1. reduce-scatter
2. all-gather

The ring structure avoids sending everything to one central worker. It uses bandwidth efficiently, but latency and topology still matter.

## All-Gather

All-gather collects shards from all workers and gives every worker the full tensor.

Example:

```text
w0 has [a]
w1 has [b]
w2 has [c]
w3 has [d]
```

After all-gather:

```text
every worker has [a, b, c, d]
```

Use cases:

- assemble tensor-parallel outputs
- gather parameter shards
- collect sequence shards

Cost concern:

```text
every worker ends with the full tensor
```

That can be memory-expensive.

## Reduce-Scatter

Reduce-scatter first reduces values, then scatters shards of the result.

Example:

```text
workers have full vectors
reduce them elementwise
worker 0 receives shard 0 of reduced result
worker 1 receives shard 1 of reduced result
...
```

Use cases:

- ZeRO-style gradient sharding
- tensor-parallel reductions
- memory-efficient distributed optimization

Reduce-scatter is often paired with all-gather.

## Broadcast

Broadcast sends data from one worker to all others.

Use cases:

- distribute initial parameters
- share configuration
- distribute random seeds
- send updated state from a coordinator

Broadcast is simple conceptually, but large broadcasts can still bottleneck startup or checkpoint restore.

## Data Parallel Training Step

Basic data-parallel step:

```text
each worker gets a different batch shard
each worker runs forward pass
each worker runs backward pass
each worker computes gradients
all-reduce gradients
each worker applies optimizer step
```

The all-reduce ensures workers stay synchronized.

## Tensor Parallel Transformer Layer

In tensor parallelism, a linear layer may be split by columns or rows.

Column-parallel:

```text
W = [W0 W1 W2 W3]
each GPU computes x @ Wi
outputs are concatenated or gathered
```

Row-parallel:

```text
x is split
W is split by rows
each GPU computes partial output
partial outputs are summed with all-reduce
```

Megatron-LM uses these ideas to split transformer layers efficiently.

Reference: https://arxiv.org/abs/1909.08053

## ZeRO Communication Pattern

ZeRO reduces memory replication by sharding optimizer states, gradients, and parameters.

The communication pattern depends on stage:

- shard optimizer state
- shard gradients
- shard parameters

This saves memory but increases communication complexity. The system trades memory for communication.

Reference: https://arxiv.org/abs/1910.02054

## Pipeline Parallelism and Bubbles

Pipeline parallelism splits layers across devices. Microbatches flow through stages.

Problem:

```text
early stages may wait for later stages
later stages may wait for early stages
```

This idle time is called a bubble.

Microbatching reduces bubble fraction but can affect memory and optimization. Scheduling matters.

Reference: https://arxiv.org/abs/1811.06965

## Communication Cost Questions

Ask:

- how many bytes move?
- how often?
- is communication intra-node or inter-node?
- does one slow worker block everyone?
- can communication overlap with compute?
- are tensors contiguous?
- is the collective topology appropriate?
- is the operation latency-bound or bandwidth-bound?

## Stragglers

A straggler is a slow worker. In synchronized training, one slow worker can block the whole step.

Causes:

- hardware variability
- network congestion
- thermal throttling
- data loading imbalance
- uneven sequence lengths
- checkpoint I/O
- transient failures

Mitigations:

- balanced data sharding
- monitoring
- timeout and restart
- elastic training, where supported
- reducing synchronization frequency, if algorithmically acceptable

## Practice

Show all-reduce for four workers, each with a two-number vector:

```text
w0: [2, 0]
w1: [1, 3]
w2: [4, 5]
w3: [0, 2]
```

Compute:

- all-reduce sum
- all-reduce average
- reduce-scatter result if the reduced vector is split into two shards

## Project Checkpoint

Write a collective communication explainer with diagrams or tables.

Include:

- all-reduce
- all-gather
- reduce-scatter
- broadcast
- where each appears in LLM training
- bytes moved estimate for one toy tensor
- how a slow worker affects the operation
