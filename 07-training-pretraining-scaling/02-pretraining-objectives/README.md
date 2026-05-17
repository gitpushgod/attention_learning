# 07.2 Pre-Training Objectives

## Purpose

Pre-training teaches broad patterns before task-specific adaptation.

The pre-training objective defines the game the model plays during training:

```text
What input does the model see?
What target must it predict?
What information is hidden?
What loss is optimized?
What would count as cheating?
```

The objective matters because models become good at the task they are optimized
to solve, not necessarily the task humans later wish they had solved.

## Decoder-Only Next-Token Prediction

Most GPT-style models use autoregressive next-token prediction.

Given:

```text
tokens = [t0, t1, t2, t3, t4]
```

Training examples are created at every position:

```text
context: [t0]             target: t1
context: [t0, t1]         target: t2
context: [t0, t1, t2]     target: t3
context: [t0, t1, t2, t3] target: t4
```

The model learns:

```text
P(next_token | previous_tokens)
```

Generation uses the same behavior repeatedly:

```text
predict next token -> append it -> predict next token -> append it
```

## Why This Objective Is Powerful

Next-token prediction looks simple, but it forces the model to learn many
patterns:

- grammar
- facts
- style
- discourse structure
- code syntax
- reasoning traces in text
- question-answer patterns
- document formatting
- multilingual regularities

The model is not explicitly told "learn grammar." Grammar helps reduce
next-token loss, so the model learns it as a useful internal structure.

## Masked Language Modeling

BERT-style masked language modeling hides some tokens and trains the model to
predict them.

Example:

```text
original: The cat sat on the mat.
masked:   The [MASK] sat on the mat.
target:   cat
```

Unlike decoder-only next-token prediction, masked language modeling can use
context from both sides:

```text
left context:  The
right context: sat on the mat
```

This is useful for representation learning and classification-style downstream
tasks, but it does not match left-to-right generation as directly.

## Denoising Objectives

Denoising objectives corrupt text and train the model to reconstruct the original
text.

Examples:

```text
delete spans
shuffle sentences
replace spans with mask tokens
add noise
```

The model learns to recover clean structure from corrupted input.

Sequence-to-sequence models such as T5 use objectives in this family.

## Contrastive Objectives

Contrastive learning trains representations by pulling related examples together
and pushing unrelated examples apart.

Example:

```text
image and matching caption: close
image and unrelated caption: far
```

This is not the default language-model pre-training objective, but it is central
to embedding models and multimodal systems.

## Objective and Architecture Fit

Objectives fit different architectures:

```text
decoder-only: next-token prediction
encoder-only: masked token prediction or representation learning
encoder-decoder: denoising or sequence-to-sequence reconstruction
embedding model: contrastive or metric-learning objective
```

You can combine ideas, but the architecture, masking pattern, and loss must agree
with the intended behavior.

## Cheating

Cheating means the training setup leaks target information.

Examples:

- no causal mask in next-token prediction
- validation documents also appear in training
- target text appears in the prompt
- padding tokens dominate the loss
- duplicate benchmark examples appear in pre-training data

Cheating can make metrics look good while real capability is weak.

## Data and Objective Fit

For any objective, ask:

```text
What examples are created from raw data?
What is the model allowed to see?
What must it predict?
Which tokens contribute to loss?
What distribution will evaluation use?
```

If the objective does not match downstream use, adaptation may need more data or
more post-training.

## Research Trail

- GPT-style decoder-only pre-training: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- BERT masked language modeling: https://arxiv.org/abs/1810.04805
- T5 text-to-text denoising and task unification: https://arxiv.org/abs/1910.10683
- GPT-3 scaling with decoder-only pre-training: https://arxiv.org/abs/2005.14165
- CLIP contrastive image-text pre-training: https://arxiv.org/abs/2103.00020

## Practice

1. Create input-target pairs for `[1, 2, 3, 4, 5]` under next-token prediction.
2. Create a masked-token example from the same sequence.
3. Explain why masked language modeling can use right context but decoder-only
   generation cannot.
4. Give one example of target leakage.
5. Write an objective spec for a tiny character-level pre-training run.

## Project Checkpoint

Write a short objective spec for your tiny pre-training run. Include raw data,
tokenization, input construction, target construction, masking, loss, and
validation split.
