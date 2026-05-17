# 09.2 Batching, Queues, and Streaming

## Purpose

Serving is not just model execution. It is request scheduling under uncertainty.

Requests arrive at different times. Prompt lengths differ. Output lengths are unknown. Some users disconnect. Some requests need tools. Some require strict latency. The serving system has to decide what to run together, when to admit new work, when to reject or queue, and how to stream partial results.

## Why Batching Helps

GPUs are efficient when they have enough parallel work. A single decode token for one user may underutilize the device. Batching groups work:

```text
request A next token
request B next token
request C next token
-> one batched decode step
```

This improves throughput because the same model weights are used for many sequences in one pass.

But batching has a latency tradeoff:

```text
wait longer for a bigger batch -> better utilization, worse queue delay
run immediately -> lower latency, lower utilization
```

Serving systems tune this balance based on workload and service-level objectives.

## Static Batching

Static batching uses a fixed batch:

```text
collect N requests
run them together until complete
```

This is simple but inefficient for variable-length generation. If one request generates 20 tokens and another generates 2,000 tokens, the short request finishes early and the batch becomes uneven. If the system waits for all requests in the batch to finish before admitting new ones, capacity is wasted.

Static batching is easiest to reason about but usually not enough for high-throughput LLM serving.

## Dynamic Batching

Dynamic batching waits briefly to collect requests that arrive close together.

Example policy:

```text
wait up to 10 ms
or until batch size reaches 32
then run
```

This is common for ordinary model serving. It works well when each request is one forward pass. LLM generation is more complex because each request needs many decode steps.

## Continuous Batching

Continuous batching, sometimes called in-flight batching, allows requests to enter and leave the batch between decode iterations.

Conceptually:

```text
step 1: A B C
step 2: A B C D      D joins
step 3: A C D        B finishes
step 4: A C D E      E joins
```

This keeps the GPU busier because finished requests free slots and new requests can be admitted without waiting for the whole batch to complete.

Continuous batching requires:

- per-request state tracking
- KV cache allocation
- scheduling policy
- stop-condition handling
- streaming outputs per request
- fairness controls

This is one reason frameworks such as vLLM and TensorRT-LLM are not just "model wrappers." They are schedulers, memory managers, and kernel orchestration systems.

## Prefill Versus Decode Scheduling

Prefill and decode have different performance profiles.

Prefill:

- processes many tokens for one request
- has more parallel compute
- can be expensive for long prompts
- determines time to first token

Decode:

- processes one token per active sequence
- repeats many times
- often memory-bandwidth-bound
- determines inter-token latency

Schedulers must decide how to mix prefill and decode work. A large prefill job can delay decode steps for active streaming users. But starving prefill means new users wait too long for first token.

Common strategies:

- reserve decode capacity
- chunk long prefills
- prioritize already-streaming requests
- batch prefills separately from decodes
- admit new requests based on KV memory availability

TensorRT-LLM documentation describes context chunking: splitting context processing into chunks so it can be batched with generation work and improve throughput when paged KV cache is enabled.

Reference: https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html

## Queues

Queues form when requests arrive faster than the system can process them.

Track:

- queue depth
- queue wait time
- oldest queued request age
- timeout rate
- rejected request rate
- retry rate
- admission-control decisions

A queue is not automatically bad. Short queues can smooth bursts. Long queues are a sign that latency is already lost.

## Tail Latency

Average latency hides pain.

Suppose:

```text
95 users get 1 second latency
5 users get 30 second latency
```

Average:

```text
(95 * 1 + 5 * 30) / 100 = 2.45 seconds
```

The average looks acceptable, but the p95 or p99 experience is bad.

Report:

- p50
- p90
- p95
- p99
- max

For interactive systems, tail latency often matters more than average latency.

## Admission Control

A serving system should know when not to accept more work.

Possible controls:

- maximum queue depth
- maximum queue wait
- maximum active tokens
- maximum active KV blocks
- maximum request prompt length
- maximum output tokens
- per-tenant quotas
- priority classes

Without admission control, a traffic spike can cause cascading failure: queues grow, latency rises, users retry, retries increase load, and the system gets worse.

## Streaming

Streaming sends partial output before generation is complete.

Instead of:

```text
wait 20 seconds
return full answer
```

the user sees:

```text
token token token ...
```

Streaming improves perceived latency, but it adds system complexity:

- each request needs an open connection
- generated tokens must be routed to the right client
- disconnects must stop generation or release resources
- partial outputs may need moderation or formatting
- errors can happen after partial output has already been sent

## Time to First Token Versus Total Time

Time to first token, or TTFT:

```text
request received -> first output token sent
```

Total generation time:

```text
request received -> final output token sent
```

A system can have good TTFT and poor total time if decode is slow. It can have poor TTFT and good decode if prefill is the bottleneck.

Measure both.

## Streaming Smoothness

Users notice uneven token delivery.

Bad:

```text
first token fast
long pause
burst of tokens
pause
burst
```

Better:

```text
steady token flow
```

Streaming smoothness depends on:

- decode scheduling
- network buffering
- server-sent events or websocket implementation
- tokenizer chunking
- client rendering
- moderation or postprocessing delays

## Fairness

If one long request monopolizes KV memory or compute, short requests may suffer. If the scheduler always prioritizes short jobs, long jobs may starve.

Fairness policies can consider:

- tenant
- request age
- prompt length
- expected output length
- paid priority
- interactive versus batch workload

There is no universally correct policy. The right scheduler depends on the product.

## Practice

Explain the difference between:

- TTFT
- inter-token latency
- total latency
- queue wait
- prefill time
- decode time

Then design a scheduling policy for:

```text
10 interactive chat users
2 long-document summarization jobs
1 batch evaluation job
```

Which work should be prioritized, and why?

## Project Checkpoint

Build a toy server that simulates:

- prefill delay based on prompt length
- per-token decode delay
- queueing
- continuous batching
- streaming tokens
- client disconnects
- maximum active KV memory

Report p50, p95, and p99 latency under different arrival rates.
