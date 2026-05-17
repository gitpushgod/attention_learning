# Module 4: Data, Tokenization, and Datasets

## Submodules

- [04.1 Data Sources and Formats](01-data-sources-formats/README.md)
- [04.2 Tokenization](02-tokenization/README.md)
- [04.3 Datasets, Splits, and Leakage](03-datasets-splits-leakage/README.md)
- [04.4 Batching, Padding, and Packing](04-batching-packing/README.md)

## Goal

Understand how raw data becomes model-ready tensors, and why data work is not a clerical prelude to "real" modeling. For language models, the dataset is one of the main design objects. It determines what the model sees, what it can imitate, which mistakes it learns, which languages and domains it handles, and which evaluations are trustworthy.

A useful mental model:

```text
model behavior = architecture + objective + optimization + data distribution
```

If the data distribution is noisy, duplicated, contaminated, mislabeled, or badly tokenized, the model can look broken even when the architecture and optimizer are correct.

## The Pipeline From Text to Tensors

A typical training pipeline looks like this:

```text
raw sources
-> ingestion
-> parsing
-> schema validation
-> normalization
-> filtering
-> deduplication
-> split assignment
-> tokenization
-> sequence construction
-> packing or padding
-> batching
-> tensors
-> loss
```

Each step changes the dataset. Each step can introduce bugs. The professional habit is to make every transformation inspectable.

For example, suppose you start with a directory of Markdown files:

```text
docs/
  intro.md
  api.md
  tutorial.md
```

After ingestion, you may represent each document as a structured record:

```json
{
  "id": "docs/api.md",
  "text": "## Authentication\nUse an API key...",
  "source": "internal_docs",
  "created_at": "2026-01-10",
  "license": "internal",
  "language": "en"
}
```

That record is not yet model input. It is a data example with enough metadata to audit later decisions. After tokenization, the same record might produce:

```json
{
  "id": "docs/api.md",
  "input_ids": [128000, 1432, 418, 72190, 198, 5560, 459, 5446, 1401],
  "num_tokens": 9,
  "source": "internal_docs",
  "split": "train"
}
```

After batching, it becomes a tensor:

```text
input_ids:      (batch, sequence_length)
attention_mask: (batch, sequence_length)
labels:         (batch, sequence_length)
```

The model never sees the original file. It sees integer IDs. This is why the path from file to tensor matters so much.

## Data Is a Contract

A dataset has a contract, even if no one writes it down. The contract answers:

- What is a record?
- Which fields are required?
- Which fields are optional?
- Which field is the model input?
- Which field is the target?
- Which fields are metadata?
- Can records be streamed independently?
- Can records be shuffled safely?
- Are examples independent, or do some belong to the same document/user/thread/problem?
- Which transformations are allowed before splitting?
- Which transformations must happen after splitting?

The contract matters because hidden assumptions become leakage. If examples from the same source document can appear in both train and validation, validation loss may look better than it should. If a target column is accidentally included in the prompt, the model may appear to solve the task while merely copying the answer.

## Tokenization Is Compression With Consequences

Language models do not consume strings. They consume token IDs. Tokenization maps text into a finite vocabulary:

```text
"unbelievable" -> ["un", "believ", "able"] -> [312, 9401, 481]
```

That mapping affects:

- sequence length
- memory use
- training speed
- rare word behavior
- code behavior
- multilingual behavior
- punctuation and whitespace behavior
- compatibility with pretrained models
- whether text can round-trip through encode/decode

A tokenizer is not just a preprocessing utility. It is part of the model interface. If you fine-tune a pretrained model, you usually keep its tokenizer because the embedding matrix was trained for that vocabulary. Changing tokenizers means changing the IDs the model receives, which breaks the learned relationship between token IDs and embeddings unless you handle the transition carefully.

Good references:

- BPE for rare words in neural machine translation: https://arxiv.org/abs/1508.07909
- Hugging Face Tokenizers documentation: https://huggingface.co/docs/tokenizers/index
- SentencePiece, a common subword tokenizer library: https://github.com/google/sentencepiece

## Dataset Splits Are Experimental Design

Train/validation/test splits are not bookkeeping. They are the experiment.

```text
train:      data used to update model parameters
validation: data used to make development decisions
test:       data used once for final measurement
```

If validation data leaks into training, validation loss becomes less meaningful. If the test set influences repeated decisions, it gradually becomes another validation set. If near-duplicates cross split boundaries, a language model can appear to generalize while retrieving memorized patterns.

Text datasets make leakage especially tricky because two examples can differ at the byte level while still being almost the same:

```text
Original:  "The transformer uses self-attention to mix information across positions."
Duplicate: "Transformers use self attention to mix information across positions."
```

Exact string matching will not catch this. You need either task-aware split rules, near-duplicate detection, or careful source-level grouping.

Research worth reading:

- Datasheets for Datasets: https://arxiv.org/abs/1803.09010
- Deduplicating Training Data Makes Language Models Better: https://arxiv.org/abs/2107.06499
- Deduplicating Training Data Mitigates Privacy Risks in Language Models: https://arxiv.org/abs/2202.06539

## Batching Is Where Semantics Meet Hardware

Models train on batches because hardware likes rectangular arrays:

```text
input_ids: (batch, sequence)
labels:    (batch, sequence)
```

Natural examples do not usually have the same length, so you either pad them or pack them.

Padding:

```text
example A: [17, 42, 91, 8]
example B: [12, 5]

padded:
[
  [17, 42, 91, 8],
  [12, 5, 0, 0]
]
```

Packing:

```text
doc A tokens + doc B tokens + doc C tokens -> fixed-length chunks
```

Padding is simple but can waste computation. Packing is efficient but easier to get wrong. If you pack unrelated documents without boundaries or mask labels incorrectly, the model may learn transitions that should not exist.

## The Minimum Dataset Report

Every dataset pipeline in this course should produce a report. At minimum:

- number of raw records
- number of records after parsing
- number removed by each filter
- number of exact duplicates removed
- number of near-duplicates removed or flagged
- split counts
- token counts by split
- min/mean/median/max document length
- percentage of examples truncated
- percentage of padding tokens in batches
- source distribution by split
- language distribution by split, if known
- license or usage constraints

This report is a debugging tool. If training behaves strangely, the first question is often not "Which optimizer should I try?" but "What did we actually train on?"

## What You Should Be Able to Do After This Module

You should be able to:

- inspect raw records and identify input, target, and metadata
- define a schema for a simple dataset
- explain why tokenization changes learning dynamics
- build and test a small tokenizer
- split a dataset without obvious leakage
- detect exact duplicates and reason about near-duplicates
- build padded and packed batches
- create input-target pairs for next-token prediction
- write a data card that makes dataset assumptions explicit
- debug at least three common data pipeline failures

Data is part of the model. Treat it with the same seriousness as the architecture.
