# 04.4 Batching, Padding, and Packing

## Purpose

Training expects batches of tensors with consistent shapes.

Raw examples are irregular. One document may tokenize to 18 tokens, another to 2,400 tokens, and another to 0 useful tokens after filtering. GPUs and TPUs do not want ragged lists of arbitrary length. They want dense rectangular tensors.

Batching is the bridge between messy examples and hardware-friendly arrays.

## What Is a Batch?

A batch groups examples so the model can process them together.

For language modeling:

```text
input_ids: (batch, sequence)
labels:    (batch, sequence)
```

For classification:

```text
input_ids:      (batch, sequence)
attention_mask: (batch, sequence)
labels:         (batch,)
```

For preference modeling:

```text
chosen_input_ids:   (batch, sequence)
rejected_input_ids: (batch, sequence)
```

The exact fields depend on the task, but the principle is the same: examples are collated into tensors with predictable shapes.

## Next-Token Prediction Targets

In causal language modeling, the model predicts the next token.

Suppose the tokenized text is:

```text
[10, 20, 30, 40, 50]
```

The input and labels are shifted:

```text
input_ids: [10, 20, 30, 40]
labels:    [20, 30, 40, 50]
```

At position 0, the model sees token `10` and should predict `20`. At position 1, it sees `10, 20` through causal attention and should predict `30`.

This shift is easy to get wrong. If `input_ids` and `labels` are identical, the model may be trained to copy the current token rather than predict the next one, depending on how the model and loss are implemented.

## Padding

Padding adds fake tokens so sequences fit one shape.

Example:

```text
example A: [17, 42, 91, 8]
example B: [12, 5]
```

Padded batch:

```text
input_ids:
[
  [17, 42, 91, 8],
  [12, 5, 0, 0]
]

attention_mask:
[
  [1, 1, 1, 1],
  [1, 1, 0, 0]
]
```

Here `0` is the pad token ID. The attention mask tells the model which positions are real tokens.

## Padding and Loss

Padding tokens should usually not contribute to the loss.

For next-token prediction, a padded example might become:

```text
input_ids: [12, 5, 0, 0]
labels:    [5, 0, 0, 0]
```

If the loss includes pad positions, the model learns to predict padding. That wastes capacity and can distort metrics.

Many PyTorch losses use an ignore index, often `-100`, for labels that should not contribute:

```text
labels: [5, -100, -100, -100]
```

The model still receives padded `input_ids`, but the loss ignores padded label positions.

## Attention Masks

An attention mask prevents the model from using padding tokens as context.

For encoder-style models, the mask usually says:

```text
1 = real token
0 = padding
```

For causal decoder-only models, there are two masking ideas:

1. padding mask: ignore fake padding tokens
2. causal mask: prevent positions from attending to future tokens

These are related but not the same. A causal mask protects the autoregressive objective. A padding mask protects the model from fake tokens.

## Dynamic Padding

Instead of padding every example to the maximum model context length, dynamic padding pads each batch only to the longest example in that batch.

Example:

```text
batch 1 max length: 128
batch 2 max length: 512
batch 3 max length: 96
```

This can save a lot of computation compared with always padding to 2,048 or 8,192 tokens.

The tradeoff is that batch shapes vary. That is usually fine in PyTorch, though highly optimized training systems sometimes prefer fixed shapes for compilation or throughput.

## Bucketing

Bucketing groups examples of similar length before batching.

Without bucketing:

```text
batch: [length 12, length 1900, length 20, length 35]
```

Everything pads to 1,900 tokens.

With bucketing:

```text
short batch: [12, 20, 35, 41]
long batch:  [1700, 1810, 1900, 1995]
```

Less padding is wasted.

The caution: if you sort the entire dataset by length and never shuffle properly, training order becomes structured. Use bucketing in a way that preserves enough randomness.

## Packing

Packing concatenates tokenized examples into fixed-length blocks.

Suppose your block size is 8:

```text
doc A: [11, 12, 13]
doc B: [21, 22]
doc C: [31, 32, 33, 34]
```

Packed stream:

```text
[11, 12, 13, <eos>, 21, 22, <eos>, 31, 32, 33, 34, <eos>]
```

Blocks:

```text
[11, 12, 13, <eos>, 21, 22, <eos>, 31]
[32, 33, 34, <eos>, ...]
```

Packing improves throughput because fewer positions are padding. It is especially useful when many examples are short.

## Packing Risks

Packing can create bad training examples if boundaries are ignored.

Risk 1: no document boundary token.

```text
last token of doc A -> first token of doc B
```

The model is trained to predict the start of an unrelated document after the end of another. Sometimes this is acceptable with an end-of-sequence marker. Without a boundary marker, it is usually wrong.

Risk 2: loss across boundaries.

If you do not want the model to learn cross-document transitions, mask the label immediately after a boundary.

Risk 3: evaluation confusion.

Packed validation loss is efficient but can hide example-level behavior. For some evaluations, you need one example at a time to compute meaningful metrics.

Risk 4: leakage through packing.

Never pack across train/validation/test boundaries. Split first, then pack within each split.

## Truncation

Truncation cuts examples to a maximum length.

This can be fine:

```text
take first 2048 tokens of a long document
```

But it can be disastrous for instruction tuning:

```text
prompt: long
answer: appears at the end
```

If truncation removes the answer, the example may no longer train the intended behavior.

For supervised examples, inspect truncation by field:

- how many prompts are truncated?
- how many answers are truncated?
- how many examples lose all target tokens?
- are long examples concentrated in one source?

## Collators

A collator is the function that turns a list of examples into a batch.

Input:

```text
[
  {"input_ids": [10, 20, 30]},
  {"input_ids": [40, 50]}
]
```

Output:

```text
{
  "input_ids": tensor([[10, 20, 30],
                       [40, 50,  0]]),
  "attention_mask": tensor([[1, 1, 1],
                            [1, 1, 0]]),
  "labels": tensor([[20, 30, -100],
                    [50, -100, -100]])
}
```

The collator is a high-risk piece of code because it creates the exact tensors used for loss computation. Test it with tiny examples.

## Batch Debugging Checklist

For every batch, check:

- `input_ids.shape`
- `labels.shape`
- `attention_mask.shape`
- padding token ID
- ignore index in labels
- number of ignored labels
- whether labels are shifted correctly
- whether any sequence is empty
- whether any sequence exceeds max length
- whether all tensors are on the expected device
- whether dtypes are correct

Useful expected dtypes:

```text
input_ids: integer type, often int64 / long
labels:    integer type for classification or token IDs
mask:      integer, boolean, or floating type depending on model API
```

## Throughput Versus Correctness

Efficient batching matters. Poor batching can waste most of your compute on padding.

But correctness comes first. A fast dataloader with shifted labels wrong is worse than a slow dataloader that trains the intended objective.

The practical workflow:

1. Build a tiny, obvious batch by hand.
2. Print every tensor.
3. Verify labels position by position.
4. Add assertions.
5. Scale up to real data.
6. Measure padding waste and throughput.
7. Optimize with dynamic padding, bucketing, or packing.

## Practice

Create input-target pairs by shifting token IDs by one position.

Use:

```text
tokens = [101, 102, 103, 104, 105]
```

Expected:

```text
input_ids = [101, 102, 103, 104]
labels    = [102, 103, 104, 105]
```

Then build a batch with a shorter example and add:

- padding
- attention mask
- ignored label positions

## Project Checkpoint

Build a batch creator that returns:

- `input_ids`
- `labels`
- `attention_mask`
- a report with padding percentage
- a tiny printed example proving the shift is correct
