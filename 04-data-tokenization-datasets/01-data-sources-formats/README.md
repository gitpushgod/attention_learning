# 04.1 Data Sources and Formats

## Purpose

Models learn from data. Data engineering mistakes become model behavior.

If a dataset contains duplicated examples, the model can overfit repeated strings. If examples are mislabeled, the model can learn the wrong mapping. If the prompt accidentally includes the answer, the model can appear intelligent while copying. If the data is mostly from one domain, the model may fail outside that domain no matter how large the model is.

This section is about turning "some files" into a dataset you can reason about.

## What Counts as a Data Source?

Sources may include:

- plain text files
- Markdown files
- HTML pages
- PDFs converted to text
- CSV tables
- JSON records
- JSONL records
- SQL databases
- application logs
- public benchmark datasets
- user-generated examples
- human preference data
- synthetic examples from another model

Each source carries assumptions. A public benchmark may be clean but small. Logs may be realistic but messy and privacy-sensitive. Synthetic data may be cheap but biased toward the generator model's habits. Human labels may be high quality but inconsistent across annotators.

For every source, track:

- owner
- collection method
- license or usage constraint
- time range
- language
- domain
- known filters
- known omissions
- privacy constraints
- intended use
- excluded use

This is not bureaucracy. It is how you avoid training a model on data you cannot legally, ethically, or scientifically defend.

## Files Are Not Examples

A common beginner mistake is to equate files with examples. Sometimes that is correct, but often it is not.

One file might contain:

- one document
- many independent records
- one conversation thread
- several prompt/answer pairs
- a long book that must be chunked
- a table whose rows are examples
- metadata plus text

Before writing pipeline code, answer:

```text
What is one training example?
```

For next-token language modeling, one example might be a chunk of tokens from a document. For instruction tuning, one example might be a conversation. For reward modeling, one example might be a prompt plus two candidate answers and a preference label. For classification, one example might be text plus a class label.

## Common Formats

### Plain Text

Plain text is simple:

```text
The transformer architecture uses attention...
```

Advantages:

- easy to inspect
- easy to stream
- easy to tokenize

Limitations:

- little metadata
- hard to track source-level attributes
- ambiguous boundaries between documents
- weak support for labels

Plain text is reasonable for tiny experiments. For serious datasets, you usually want structured records.

### CSV

CSV is common for tabular supervised learning:

```csv
id,text,label
001,"The answer is correct.",positive
002,"The response ignores the question.",negative
```

CSV is convenient but fragile. Quoting, commas, line breaks, encodings, and missing values can all create parsing bugs. Use a real CSV parser. Do not split lines on commas manually.

### JSON

JSON represents nested structure:

```json
{
  "id": "ex_001",
  "messages": [
    {"role": "user", "content": "Explain gradient descent."},
    {"role": "assistant", "content": "Gradient descent updates parameters..."}
  ],
  "source": "course_examples",
  "license": "internal"
}
```

JSON is good for one file containing a list of examples. For large datasets, a single giant JSON array is awkward because you may need to load the whole file to parse it.

### JSONL

JSONL means one JSON object per line:

```jsonl
{"id":"ex_001","text":"First example","label":"A"}
{"id":"ex_002","text":"Second example","label":"B"}
```

JSONL is often the best default for machine learning datasets because:

- each line can be parsed independently
- it streams well
- partial failures are easier to isolate
- appending new records is simple
- command-line inspection is easy

The tradeoff is that each record must fit on one line after escaping internal newlines.

## Schema Design

A schema defines what every record must contain. A minimal text dataset schema might be:

```json
{
  "id": "string",
  "text": "string",
  "source": "string",
  "license": "string",
  "created_at": "string or null",
  "metadata": "object"
}
```

An instruction-tuning schema might be:

```json
{
  "id": "string",
  "messages": [
    {"role": "system", "content": "string"},
    {"role": "user", "content": "string"},
    {"role": "assistant", "content": "string"}
  ],
  "source": "string",
  "quality": "number or string",
  "metadata": "object"
}
```

A preference dataset schema might be:

```json
{
  "id": "string",
  "prompt": "string",
  "chosen": "string",
  "rejected": "string",
  "annotator_id": "string or null",
  "source": "string"
}
```

The schema should make the task obvious. If another engineer cannot tell which field is input and which field is target, the schema is too vague.

## Input, Target, and Metadata

Every supervised or preference-based dataset has at least three conceptual categories:

```text
input:    what the model sees
target:   what the model should predict or prefer
metadata: information for filtering, auditing, grouping, or analysis
```

Example:

```json
{
  "question": "What does softmax do?",
  "answer": "It converts scores into a probability distribution.",
  "source": "course_qna",
  "difficulty": "intro",
  "author": "curriculum"
}
```

Here:

- input: `question`
- target: `answer`
- metadata: `source`, `difficulty`, `author`

Metadata should usually not be placed in the prompt unless the model is supposed to use it. Metadata is for the pipeline. Input is for the model.

## Validation Checks

Before tokenization, validate records.

Check:

- required fields exist
- field types are correct
- strings are non-empty
- IDs are unique
- text encoding is valid
- labels are in the allowed set
- conversation roles are in the allowed set
- message order is valid
- source and license are present
- examples are not too short or too long

Bad records should be counted and logged. Do not silently drop half the dataset and then wonder why training changed.

## Data Cards

Data cards, inspired by the Datasheets for Datasets paper, make dataset assumptions explicit. They are especially valuable because future users of a dataset often inherit it without knowing why it was created or filtered.

A useful data card includes:

- dataset name
- source list
- collection process
- size before and after filtering
- schema
- preprocessing steps
- deduplication method
- split method
- known limitations
- known biases
- privacy review
- license and usage constraints
- intended use
- not intended use
- evaluation caveats

Reference: https://arxiv.org/abs/1803.09010

## A Small Data Card Example

```text
Dataset: toy_math_explanations_v1

Purpose:
  Small instruction-tuning dataset for explaining introductory AI math concepts.

Sources:
  Handwritten course examples.

Schema:
  id, messages, topic, difficulty, source.

Size:
  120 examples before filtering, 113 after removing empty or duplicate prompts.

Preprocessing:
  Trimmed whitespace, normalized line endings, removed examples under 20 characters.

Splits:
  Grouped by topic, then assigned 80 percent train, 10 percent validation, 10 percent test.

Known limitations:
  English-only. Introductory level. Does not cover advanced measure-theoretic probability.

Intended use:
  Testing data pipeline and instruction format code.

Not intended use:
  Benchmarking general mathematical reasoning.
```

## Practice

Take one JSONL-style record and identify:

1. input fields
2. target fields
3. metadata fields
4. fields that should never be shown to the model
5. fields that must be preserved for auditing

Then write a schema check that rejects malformed records.

## Project Checkpoint

Write a data card for a small local text dataset. Include at least one concrete example record and at least five validation checks.
