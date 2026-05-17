# 07.4 Scaling and Distributed Intuition

## Purpose

Scaling is optimization under compute, memory, data, and communication
constraints.

It is tempting to treat scaling as:

```text
make the model bigger
```

But useful scaling asks a more precise question:

```text
Given this compute budget, what mixture of model size, training tokens, data
quality, context length, and system parallelism gives the best result?
```

## Scaling Axes

Important axes:

- model parameters
- training tokens
- batch size
- context length
- compute budget
- data quality
- training duration
- optimizer memory
- activation memory
- communication bandwidth
- inference cost

Changing one axis usually changes the others.

## Parameter Memory

A rough estimate:

```text
parameter_memory = parameter_count * bytes_per_parameter
```

Example:

```text
1B parameters in FP16 = 1,000,000,000 * 2 bytes = 2 GB
```

But training memory is larger than parameter memory because you also need
gradients, optimizer states, activations, and temporary buffers.

## Activation Memory

Activations are intermediate values saved for backpropagation.

They scale with:

- batch size
- sequence length
- hidden size
- number of layers
- precision

Long context can be expensive because attention also creates matrices related to
sequence length.

For attention scores:

```text
scores: (batch, heads, sequence, sequence)
```

Doubling sequence length can more than double memory and compute in standard
attention.

## Tokens per Second

Throughput matters because training is token processing.

Track:

```text
tokens_per_second = batch_size * sequence_length * steps_per_second
```

If you only track steps per second, you can misread performance when batch size
or sequence length changes.

## Scaling Laws

Scaling-law research found that language model loss often improves smoothly as
compute, data, and parameter count increase.

The practical lesson is not "always train the biggest model." It is:

```text
measure predictable tradeoffs and allocate compute deliberately
```

Kaplan-style scaling emphasized relationships among model size, dataset size,
and compute. Chinchilla-style compute-optimal scaling argued that many large
models were too parameter-heavy and too data-light for their training compute.

## Data Quality

More tokens are not automatically better.

Bad data can teach:

- duplication
- spam
- hallucinated facts
- formatting artifacts
- toxic behavior
- benchmark leakage
- low-quality code

Data quality affects scaling. A smaller amount of high-quality data may beat a
larger amount of noisy data for some goals.

## Distributed Training

Large training may split work in several ways.

### Data Parallelism

Each worker has a copy of the model and processes different batches.

```text
worker 1: batch A
worker 2: batch B
worker 3: batch C
```

Gradients are synchronized across workers.

Benefit:

```text
more throughput
```

Cost:

```text
gradient communication
```

### Tensor Parallelism

Split individual matrix operations across devices.

Useful when one layer is too large or too slow for one device.

Cost:

```text
communication inside model layers
```

### Pipeline Parallelism

Split layers across devices.

```text
device 1: layers 0-5
device 2: layers 6-11
device 3: layers 12-17
```

Cost:

```text
pipeline bubbles and activation transfers
```

### Optimizer State Sharding

Shard optimizer states, gradients, or parameters across devices.

This reduces per-device memory but increases coordination complexity.

## Communication Overhead

Distributed training is not free. Devices must communicate:

- gradients
- activations
- parameters
- optimizer shards

If communication is slow, adding more devices may not improve throughput much.

Useful questions:

```text
Are devices waiting on communication?
Is batch size large enough to amortize synchronization?
Is the model too small for this many devices?
Is the network topology a bottleneck?
```

## Small Scaling Experiments

You can learn scaling intuition without giant compute.

Try:

```text
same data, different model widths
same model, different token budgets
same model, different context lengths
same model, clean vs noisy data
same model, different batch sizes
```

Track:

- parameter count
- train loss
- validation loss
- tokens per second
- memory
- sample quality

Then write what changed and what did not.

## Research Trail

- Scaling Laws for Neural Language Models:
  https://arxiv.org/abs/2001.08361
- Training Compute-Optimal Large Language Models:
  https://arxiv.org/abs/2203.15556
- GPT-3 / few-shot scaling:
  https://arxiv.org/abs/2005.14165
- Megatron-LM tensor parallelism:
  https://arxiv.org/abs/1909.08053
- ZeRO optimizer state sharding:
  https://arxiv.org/abs/1910.02054

## Practice

1. Compare parameter memory for 100M, 1B, and 7B parameters in FP16.
2. Explain why training memory is larger than parameter memory.
3. Compute tokens per second from batch size, sequence length, and steps per
   second.
4. Explain data parallelism, tensor parallelism, and pipeline parallelism in one
   paragraph each.
5. Design a small scaling experiment across model widths or depths.

## Project Checkpoint

Run a small scaling experiment across model widths or depths and report quality
vs speed. Include a table with parameter count, validation loss, tokens per
second, memory, and sample notes.
