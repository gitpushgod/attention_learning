# AI Engineering Glossary

## Core Math

- scalar: one number
- vector: ordered list of numbers
- matrix: two-dimensional table of numbers
- tensor: multi-axis array of numbers
- dot product: sum of pairwise products between two vectors
- gradient: direction and rate of loss change with respect to parameters
- loss: scalar objective minimized during training
- logits: raw model scores before softmax
- softmax: function that turns scores into probabilities
- entropy: measure of distribution uncertainty

## Tensor Programming

- shape: size of each tensor axis
- dtype: numerical storage format
- device: CPU, GPU, or other accelerator where a tensor lives
- broadcasting: implicit expansion of size-one or missing axes
- stride: memory step needed to move along each axis
- autograd: automatic gradient computation
- parameter: trainable tensor
- activation: intermediate tensor produced during a forward pass

## Transformers

- token: discrete unit processed by a language model
- embedding: learned vector for a token or position
- query: vector representing what a token looks for
- key: vector representing what a token offers for matching
- value: vector representing information copied through attention
- attention score: similarity score between query and key
- attention weight: normalized score after softmax
- causal mask: mask that prevents looking at future tokens
- head: one parallel attention operation
- MLP: per-token feed-forward network inside a transformer block
- residual connection: addition that preserves and updates representations
- layer norm: normalization applied to stabilize training

## Training

- supervised learning: training from input-target examples
- feature: input value used by a model
- label: target value for supervised learning
- prediction: model output
- baseline: simple reference method used for comparison
- train split: data used to update parameters
- validation split: held-out data used during development
- test split: held-out data used for final evaluation
- overfitting: memorizing training data instead of generalizing
- underfitting: failing to learn the training pattern
- data leakage: evaluation or training uses information it should not have
- metric: measurement used to judge model behavior
- accuracy: fraction of predictions that are correct
- precision: fraction of predicted positives that are actually positive
- recall: fraction of actual positives found by the model
- regression: predicting continuous values
- classification: predicting categories
- pre-training: broad training on large datasets before specialization
- fine-tuning: adapting a model to a narrower task or behavior
- batch: group of examples processed together
- epoch: pass through a dataset
- optimizer: algorithm that updates parameters
- learning rate: step size for optimization
- weight decay: regularization on weights
- gradient clipping: limiting gradient magnitude
- checkpoint: saved training state
- validation loss: loss on held-out data

## Alignment and RL

- policy: action-selection rule
- reward: scalar feedback signal
- return: accumulated future reward
- value function: estimate of future return
- advantage: outcome compared with expectation
- RLHF: reinforcement learning from human feedback
- reward model: model trained to score outputs
- policy drift: optimized policy moving too far from a reference
- reward hacking: exploiting the reward without satisfying the real goal
- LoRA: low-rank adaptation method for parameter-efficient fine-tuning

## Inference

- inference: running a trained model to produce outputs
- prefill: processing the input prompt
- decode: generating new tokens one step at a time
- KV cache: stored attention keys and values for previous tokens
- time to first token: delay before the first generated token appears
- throughput: work completed per unit time
- latency: time for one request or operation
- quantization: lower-precision representation of weights or activations
- batching: grouping requests or examples together
- streaming: sending partial output before completion

## GPU Systems

- kernel: function executed on the GPU
- thread: one GPU execution lane
- block: group of GPU threads
- grid: collection of blocks
- warp: group of threads scheduled together
- global memory: large GPU memory
- shared memory: faster memory shared within a block
- register: very fast per-thread storage
- stream: ordered queue of GPU work
- arithmetic intensity: operations per byte moved
- fusion: combining operations to reduce memory movement or launch overhead

## Distributed Systems and Networking

- IP address: network address for a machine or interface
- port: endpoint number for a process on a machine
- DNS: system mapping names to network addresses
- TCP: reliable ordered byte-stream protocol
- UDP: datagram protocol without TCP-style reliability
- TLS: encryption and identity layer
- HTTP: request-response application protocol
- HTTP/2: multiplexed protocol often used by gRPC
- WebSocket: long-lived bidirectional connection
- gRPC: remote procedure call framework often using HTTP/2 and protobuf
- load balancer: component that distributes traffic across backends
- backpressure: slowing intake when downstream work is overloaded
- timeout: maximum wait before treating an operation as failed
- retry: repeating a failed operation
- idempotency: property that repeating an operation has the same effect
- all-reduce: collective operation combining values across workers
- all-gather: collective operation gathering shards from workers
- reduce-scatter: collective operation reducing and distributing shards

## Production

- observability: ability to understand system behavior from metrics, logs, and traces
- p50/p95/p99 latency: latency percentiles
- canary: limited rollout to detect problems early
- rollback: reverting to a previous known-good version
- prompt injection: malicious or accidental instruction that subverts intended behavior
- redaction: removing sensitive data from logs or outputs
- evaluation harness: repeatable system for testing model behavior
