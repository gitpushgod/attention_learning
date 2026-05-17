# Appendix: Terms, Frontier Reading, and Source Map

This appendix is the course reference shelf. Use it when you hit an unfamiliar term, want primary sources, or need a reading path from foundations to frontier systems.

The course goal is not to memorize every paper. The goal is to build a working map:

```text
math
-> tensors
-> neural networks
-> transformers
-> training
-> alignment
-> inference
-> GPU kernels
-> distributed systems
-> production AI
```

## How To Use This Appendix

For each topic:

1. Read the definition.
2. Connect it to the module where it appears.
3. Read one primary source.
4. Implement or simulate the smallest version.
5. Write down the tradeoff.

If a paper feels too hard, do not bounce off the course. Read the abstract, introduction, one diagram, and conclusion. Then return after implementing the toy version.

## Core Terms

### Tensor

A tensor is a multi-dimensional array. Scalars are zero-dimensional tensors, vectors are one-dimensional tensors, matrices are two-dimensional tensors, and deep learning uses tensors with many axes.

Common shapes:

```text
batch of vectors:         (B, C)
token IDs:                (B, T)
hidden states:            (B, T, C)
attention scores:         (B, H, T, T)
logits over vocabulary:   (B, T, V)
```

### Shape

Shape is the size of each tensor axis. Most deep learning bugs are shape bugs hiding inside correct-looking code.

Always ask:

```text
What does each axis mean?
```

### Dtype

Dtype is the numeric representation, such as fp32, fp16, bf16, fp8, int8, or int4. Dtype affects memory, speed, numerical stability, and hardware kernel choice.

### Gradient

A gradient tells how a small change in a parameter changes the loss. If the gradient points uphill, optimizers usually step in the opposite direction to reduce loss.

### Chain Rule

The chain rule explains how derivatives pass through composed functions. Backpropagation applies the chain rule through the computation graph.

If:

```text
z = f(y)
y = g(x)
```

then:

```text
dz/dx = dz/dy * dy/dx
```

### Loss

Loss is the scalar objective optimized during training. Examples:

- mean squared error for regression
- cross-entropy for classification
- next-token cross-entropy for language modeling
- preference loss for DPO-style alignment

### Logits

Logits are raw model scores before softmax. They can be negative and do not need to sum to one.

### Softmax

Softmax converts scores into a probability distribution:

```text
softmax(x_i) = exp(x_i) / sum_j exp(x_j)
```

Stable softmax subtracts the row maximum before exponentiation.

### Token

A token is the discrete unit a language model processes. Tokens may be words, subwords, bytes, characters, or special markers.

### Tokenizer

A tokenizer maps text to token IDs and back:

```text
encode(text) -> ids
decode(ids) -> text
```

The tokenizer is part of the model contract.

### Embedding

An embedding maps an ID to a vector. Token embeddings turn token IDs into vectors the model can process.

### Attention

Attention lets each token gather information from other tokens. Queries ask what a token is looking for, keys advertise what each token contains, and values carry the information to mix.

Scaled dot-product attention:

```text
scores = Q K^T / sqrt(d_head)
weights = softmax(scores)
output = weights V
```

### Causal Mask

A causal mask prevents a decoder from attending to future tokens. It is what makes next-token training valid.

### Transformer Block

A transformer block combines:

- attention
- MLP
- residual connections
- normalization

Modern decoder block:

```text
x = x + attention(norm(x))
x = x + mlp(norm(x))
```

### MLP

The MLP inside a transformer transforms each token position independently across feature dimensions. Attention mixes across positions. The MLP computes per position.

### Residual Connection

A residual connection adds a block's output back to its input:

```text
x_next = x + block(x)
```

Residuals improve optimization and preserve information.

### LayerNorm and RMSNorm

Normalization stabilizes activation scale. LayerNorm normalizes using mean and variance. RMSNorm uses root mean square and skips mean subtraction.

RMSNorm paper: https://arxiv.org/abs/1910.07467

### Pretraining

Pretraining is broad training on large data before specialization. For LLMs, this is often next-token prediction over large text/code mixtures.

### Fine-Tuning

Fine-tuning adapts a pretrained model to a narrower task or behavior.

### Instruction Tuning

Instruction tuning trains a model to follow natural-language instructions using supervised examples.

### Preference Data

Preference data compares outputs, often as chosen versus rejected responses.

### Reward Model

A reward model predicts human or synthetic preferences and can be used to guide policy optimization.

### RLHF

RLHF means reinforcement learning from human feedback. It usually includes supervised fine-tuning, reward modeling, and policy optimization.

### DPO

Direct Preference Optimization trains directly from preference pairs without explicitly training a separate reward model in the same way PPO-style RLHF does.

Reference: https://arxiv.org/abs/2305.18290

### LoRA

LoRA is a parameter-efficient fine-tuning method. It freezes the base model and trains low-rank adapter matrices.

Reference: https://arxiv.org/abs/2106.09685

### QLoRA

QLoRA fine-tunes quantized models using low-rank adapters and memory-saving techniques.

Reference: https://arxiv.org/abs/2305.14314

### Prefill

Prefill is the inference phase that processes the input prompt and builds the initial KV cache.

### Decode

Decode is the inference phase that generates tokens one at a time.

### KV Cache

The KV cache stores previous attention keys and values so the model does not recompute them at every decode step.

Memory formula:

```text
KV bytes = batch * sequence * layers * kv_heads * head_dim * 2 * bytes_per_element
```

### PagedAttention

PagedAttention stores KV cache in blocks, reducing memory waste for variable-length requests.

Reference: https://arxiv.org/abs/2309.06180

### Quantization

Quantization stores numbers with fewer bits. It can target weights, activations, or KV cache.

### TurboQuant

TurboQuant is a Google Research vector quantization method for aggressive online compression while preserving high-dimensional geometry, relevant to KV cache and vector search.

References:

- https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- https://arxiv.org/abs/2504.19874

### Speculative Decoding

Speculative decoding uses a cheaper draft model to propose tokens and a target model to verify them.

Reference: https://proceedings.mlr.press/v202/leviathan23a.html

### GPU Kernel

A GPU kernel is a function launched over many GPU threads.

### Warp

A warp is a group of GPU threads scheduled together. On NVIDIA GPUs, it is commonly 32 threads.

### Arithmetic Intensity

Arithmetic intensity is operations per byte moved. Low-intensity operations are often memory-bound. High-intensity operations can be compute-bound.

### All-Reduce

All-reduce combines values across workers and returns the result to every worker. It is central to data-parallel gradient synchronization.

### Tensor Parallelism

Tensor parallelism splits tensor operations across devices, often inside transformer layers.

### Pipeline Parallelism

Pipeline parallelism splits layers across devices.

### ZeRO

ZeRO shards training states such as optimizer state, gradients, and parameters to reduce memory replication.

Reference: https://arxiv.org/abs/1910.02054

### Evaluation Harness

An evaluation harness is a repeatable system for running prompts/tasks, recording outputs, scoring results, and tracking regressions.

### Prompt Injection

Prompt injection is an attack where text seen by the model attempts to override intended instructions or misuse tools.

OWASP LLM Top 10: https://owasp.org/www-project-top-10-for-large-language-model-applications/

## Foundational Papers and Articles

### Learning Philosophy

- The Bitter Lesson, Rich Sutton: http://www.incompleteideas.net/IncIdeas/BitterLesson.html

Why it matters: much progress comes from scalable methods that use computation effectively, not brittle hand-coded knowledge.

### Deep Learning Foundations

- Deep Learning book, Goodfellow, Bengio, Courville: https://www.deeplearningbook.org/
- Pattern Recognition and Machine Learning, Bishop: https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/

Why they matter: these build the math and modeling foundation behind modern neural networks.

### Transformers

- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- BERT: https://arxiv.org/abs/1810.04805
- GPT-3: https://arxiv.org/abs/2005.14165
- RoPE / RoFormer: https://arxiv.org/abs/2104.09864
- RMSNorm: https://arxiv.org/abs/1910.07467

Why they matter: they define the architecture family, positional methods, and normalization choices used throughout LLM systems.

### Scaling and Training

- Scaling Laws for Neural Language Models: https://arxiv.org/abs/2001.08361
- Chinchilla / compute-optimal training: https://arxiv.org/abs/2203.15556
- Megatron-LM: https://arxiv.org/abs/1909.08053
- ZeRO: https://arxiv.org/abs/1910.02054
- GPipe: https://arxiv.org/abs/1811.06965

Why they matter: they connect model quality to compute, data, parameters, and distributed systems.

### Data and Tokenization

- BPE for rare words: https://arxiv.org/abs/1508.07909
- Datasheets for Datasets: https://arxiv.org/abs/1803.09010
- Deduplicating Training Data Makes Language Models Better: https://arxiv.org/abs/2107.06499
- Deduplicating Training Data Mitigates Privacy Risks: https://arxiv.org/abs/2202.06539
- Hugging Face Tokenizers docs: https://huggingface.co/docs/tokenizers/index

Why they matter: data and tokenization define what the model sees and how evaluation can be trusted.

### Alignment and Preference Learning

- InstructGPT / RLHF: https://arxiv.org/abs/2203.02155
- Constitutional AI: https://arxiv.org/abs/2212.08073
- Direct Preference Optimization: https://arxiv.org/abs/2305.18290
- LoRA: https://arxiv.org/abs/2106.09685
- QLoRA: https://arxiv.org/abs/2305.14314

Why they matter: they explain how pretrained models are adapted into useful assistants.

### Inference and Serving

- FlashAttention: https://arxiv.org/abs/2205.14135
- FlashAttention-2: https://arxiv.org/abs/2307.08691
- PagedAttention / vLLM: https://arxiv.org/abs/2309.06180
- vAttention: https://arxiv.org/abs/2405.04437
- KIVI: https://arxiv.org/abs/2402.02750
- TurboQuant: https://arxiv.org/abs/2504.19874
- Speculative Decoding: https://proceedings.mlr.press/v202/leviathan23a.html
- Medusa: https://arxiv.org/abs/2401.10774

Why they matter: they show how LLM serving is constrained by memory movement, KV cache, batching, and decode seriality.

### GPU and Systems

- CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- CUDA Best Practices Guide: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- Triton docs: https://triton-lang.org/main/index.html
- TensorRT docs: https://docs.nvidia.com/deeplearning/tensorrt/
- TensorRT-LLM docs: https://nvidia.github.io/TensorRT-LLM/
- NCCL docs: https://docs.nvidia.com/deeplearning/nccl/
- Roofline model: https://crd.lbl.gov/assets/pubs_presos/roofline-paper.pdf

Why they matter: they explain the hardware and runtime substrate beneath LLM training and inference.

### Evaluation, Risk, and Production

- HELM: https://arxiv.org/abs/2211.09110
- BIG-bench: https://arxiv.org/abs/2206.04615
- OpenAI Evals: https://github.com/openai/evals
- NIST AI Risk Management Framework: https://www.nist.gov/itl/ai-risk-management-framework
- NIST Generative AI Profile: https://www.nist.gov/itl/ai-risk-management-framework/generative-artificial-intelligence-profile
- OWASP Top 10 for LLM Applications: https://owasp.org/www-project-top-10-for-large-language-model-applications/

Why they matter: model quality must be evaluated, governed, monitored, and secured.

## Reading Paths

### Path 1: Understand How LLMs Work

Read:

1. Attention Is All You Need
2. BPE for rare words
3. GPT-3
4. RoPE
5. Scaling Laws
6. Chinchilla

Build:

- tokenizer
- attention implementation
- transformer block
- tiny next-token model
- scaling experiment

### Path 2: Understand How LLMs Are Trained

Read:

1. Deep Learning book chapters on optimization
2. Scaling Laws
3. Chinchilla
4. Megatron-LM
5. ZeRO
6. GPipe

Build:

- PyTorch training loop
- gradient accumulation demo
- checkpointing simulation
- distributed collectives explainer

### Path 3: Understand Alignment

Read:

1. InstructGPT
2. Constitutional AI
3. DPO
4. LoRA
5. QLoRA

Build:

- supervised instruction-tuning dataset
- preference dataset
- reward model toy
- DPO loss derivation
- LoRA adapter simulation

### Path 4: Understand Inference and Serving

Read:

1. FlashAttention
2. PagedAttention / vLLM
3. KIVI
4. TurboQuant
5. Speculative Decoding
6. TensorRT-LLM docs

Build:

- inference loop
- KV cache simulator
- continuous batching simulator
- quantization report
- latency/throughput benchmark

### Path 5: Understand GPUs for LLMs

Read:

1. CUDA Programming Guide execution model sections
2. CUDA Best Practices memory sections
3. Roofline model
4. Triton docs tutorials
5. FlashAttention

Build:

- vector add kernel reading report
- roofline estimate
- PyTorch profiler lab
- fused operation benchmark
- Triton kernel walkthrough

### Path 6: Understand Production AI

Read:

1. HELM
2. OpenAI Evals
3. NIST AI RMF
4. NIST Generative AI Profile
5. OWASP LLM Top 10

Build:

- evaluation harness
- golden prompt set
- observability dashboard spec
- prompt injection tests
- production readiness checklist

## Concepts To Be Able To Explain From Memory

By the end of the course, you should be able to explain:

- why softmax needs numerical stabilization
- how the chain rule powers backpropagation
- why tensor shapes matter
- why tokenization affects context length and quality
- how attention computes weighted retrieval
- why causal masking is required for next-token prediction
- how a transformer block combines attention and MLP computation
- what pretraining optimizes
- why validation leakage makes metrics misleading
- how LoRA adapts a model cheaply
- what reward hacking means
- why KV cache makes decoding faster but memory-hungry
- why long context stresses serving systems
- why quantization can improve speed and memory but risks quality
- what TurboQuant tries to preserve
- why GPUs care about memory coalescing and arithmetic intensity
- why all-reduce is central to data-parallel training
- how ZeRO trades communication for memory
- why production AI needs evaluation, monitoring, rollback, and threat modeling

## Capstone Source Requirements

Your final capstone should cite at least:

- one transformer or architecture paper
- one data or evaluation source
- one training or alignment source
- one inference or serving source
- one GPU or systems source
- one safety, privacy, or production source

The capstone should not only say what you built. It should say which tradeoffs you made and which sources informed those tradeoffs.
