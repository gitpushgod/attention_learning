# 08.1 Supervised Fine-Tuning and PEFT

## Purpose

Fine-tuning adapts a pre-trained model to a narrower behavior, domain, format, or
task distribution.

Pre-training teaches broad next-token prediction. Fine-tuning changes the data
distribution the model imitates:

```text
base model: predict text from broad internet-scale data
fine-tuned model: predict responses in a desired task format
```

For assistants, this usually means learning how to respond to instructions,
follow a chat template, use tools, refuse unsafe requests, and produce answers at
the desired level of detail.

## Supervised Fine-Tuning

Supervised fine-tuning, or SFT, trains on input-output examples:

```text
prompt -> desired response
```

Example:

```text
prompt:
Summarize this paragraph in three bullet points: ...

target response:
- ...
- ...
- ...
```

The training objective is still next-token prediction, but the loss is applied to
the target response tokens.

## Loss Masking

In instruction tuning, the prompt is context, not the answer the model should be
punished for failing to generate.

Training record:

```text
<system>You are helpful.</system>
<user>Explain gradient descent.</user>
<assistant>Gradient descent updates parameters...</assistant>
```

Usually:

```text
system/user/template tokens: no loss
assistant response tokens: loss
```

If you compute loss on prompt tokens, the model spends capacity learning to copy
the prompt format rather than learning the desired assistant behavior.

## Formatting Matters

Chat models are sensitive to templates:

```text
system message
user message
assistant message
separators
end-of-turn tokens
tool-call syntax
```

Bad formatting can make strong data weak.

Common formatting bugs:

- missing end-of-turn tokens
- inconsistent role names
- training on one template and serving with another
- computing loss on user messages
- including hidden grading notes in the target response
- mixing tool-call formats without labels

Always inspect rendered training examples before training.

## What SFT Learns Well

SFT is good at teaching:

- response format
- common task patterns
- domain-specific terminology
- tool-call syntax
- short demonstrations of desired style
- refusal templates
- structured outputs such as JSON

SFT is especially useful when there is a clear target answer or target format.

## What SFT Does Not Fully Solve

SFT is weaker when:

- many responses are acceptable
- quality is comparative
- the target requires subtle judgment
- the model must choose between helpfulness and safety
- the dataset contains only positive examples
- the desired behavior is "do not do this tempting bad thing"

That is why preference learning is often layered after SFT.

## Parameter-Efficient Fine-Tuning

Full fine-tuning updates every parameter. For large models, that can be
expensive:

```text
parameters
gradients
optimizer states
activation memory
checkpoints
```

Parameter-efficient fine-tuning updates a smaller set of parameters while
keeping most base weights frozen.

Common methods:

- LoRA
- QLoRA
- adapters
- prompt tuning

## LoRA Intuition

LoRA freezes a base weight matrix and learns a low-rank update.

Full linear layer:

```text
y = x @ W
```

LoRA-style layer:

```text
y = x @ W_frozen + scale * x @ A @ B
```

Shapes:

```text
W_frozen: (input_dim, output_dim)
A:        (input_dim, rank)
B:        (rank, output_dim)
```

If `rank` is small, `A @ B` has far fewer trainable parameters than `W`.

Example:

```text
W: (4096, 4096)
full parameters = 4096 * 4096 = 16,777,216

rank = 8
A: (4096, 8) -> 32,768
B: (8, 4096) -> 32,768
LoRA parameters = 65,536
```

The adapter has about 256 times fewer trainable parameters in this example.

## QLoRA Intuition

QLoRA freezes a quantized base model and trains LoRA adapters through it.

High-level idea:

```text
base model weights: stored in low precision
LoRA adapters: trained
gradients: flow through the frozen quantized model into adapters
```

This reduces memory enough to fine-tune much larger models on limited hardware,
but the quantization and adapter capacity introduce their own engineering
tradeoffs.

## Choosing What to Tune

Important choices:

- target modules: attention projections, MLP projections, or both
- rank
- adapter scaling
- dropout
- learning rate
- quantization type
- sequence length
- batch size
- whether to tune embeddings or output head

Higher rank gives more capacity but uses more memory and can overfit.

## Evaluation

For any fine-tune, track:

- train loss
- validation loss
- exact-format success
- task-specific metrics
- before/after examples
- regression prompts
- safety prompts
- latency and memory
- whether the adapter overfits the training style

Do not trust a fine-tune only because loss decreased.

## Research Trail

- LoRA: Low-Rank Adaptation of Large Language Models:
  https://arxiv.org/abs/2106.09685
- QLoRA: Efficient Finetuning of Quantized LLMs:
  https://arxiv.org/abs/2305.14314
- InstructGPT as an SFT plus preference-optimization pipeline:
  https://arxiv.org/abs/2203.02155

## Practice

1. Create five prompt-response examples and define which tokens should contribute
   to loss.
2. Render one example into a chat template and mark the masked tokens.
3. Compute LoRA parameter count for a `4096 x 4096` matrix with ranks `4`, `8`,
   and `16`.
4. Explain one case where full fine-tuning may outperform PEFT.
5. Explain one case where PEFT is the better engineering choice.

## Project Checkpoint

Implement a LoRA-style low-rank update for a linear layer and compare trainable
parameter counts against full fine-tuning.
