# Module 4 Projects

These projects turn the data chapter into working infrastructure. Each project should produce code and a written report. The report matters because data pipelines are hard to review if the only artifact is a script that silently transforms files.

## Project 4.1: Character Tokenizer With Tests

Build a simple character tokenizer from scratch.

This tokenizer is not meant to beat production tokenizers. It is meant to make the tokenizer contract explicit.

### Required API

Implement:

```text
fit(texts) -> vocabulary
encode(text, add_special_tokens=True) -> list[int]
decode(ids, skip_special_tokens=True) -> str
save(path)
load(path)
```

Include special tokens:

```text
<pad>
<unk>
<bos>
<eos>
```

Choose fixed IDs for these tokens and document them. For example:

```text
<pad> = 0
<unk> = 1
<bos> = 2
<eos> = 3
```

### Required Tests

Test:

- round-trip encoding and decoding
- unknown character handling
- empty string
- whitespace preservation
- newlines
- punctuation
- special token insertion
- batch encoding
- saving and loading vocabulary

Add explicit assertions for:

- every encoded ID is in the vocabulary
- special token IDs are stable after saving and loading
- decoded text matches expected text for round-trip cases
- unknown characters map to `<unk>`

### Required Report

Explain:

- why character tokenization has a small vocabulary
- why it creates long sequences
- how unknown characters are handled
- why special token IDs must be stable
- whether `decode(encode(text)) == text` always holds

## Project 4.2: Dataset Builder

Build a local text dataset pipeline that reads raw files and produces model-ready training blocks.

### Pipeline

Your pipeline should perform:

```text
read files
-> create records
-> validate schema
-> normalize text
-> filter bad records
-> exact deduplication
-> split assignment
-> tokenization
-> fixed-length sequence creation
-> dataset report
```

### Required Record Format

Represent each record as:

```json
{
  "id": "string",
  "text": "string",
  "source": "string",
  "metadata": {}
}
```

### Required Filters

Include at least:

- empty text
- text shorter than a configurable character threshold
- text longer than a configurable character threshold
- duplicate normalized text
- missing source

Every filter should report how many records it removed.

### Splitting

Implement a deterministic train/validation/test split. Use a seed or stable hash so the same input produces the same split.

Report:

- number of examples per split
- number of tokens per split
- source distribution per split
- average and maximum token length

### Sequence Creation

Create next-token training examples:

```text
input_ids = block[:-1]
labels    = block[1:]
```

Add assertions that shapes match.

### Required Report

Produce a human-readable report:

```text
Raw records:
Valid records:
Removed empty:
Removed too short:
Removed too long:
Removed duplicates:

Train examples:
Validation examples:
Test examples:

Train tokens:
Validation tokens:
Test tokens:

Average tokens per record:
Max tokens per record:
Percent truncated:
```

This project is successful when a reader can tell exactly what happened to the data.

Add tests or assertions for:

- every output record has a unique ID
- split assignment is deterministic
- no exact duplicate normalized text appears across splits
- `input_ids` and `labels` have the same shape
- no example is silently empty after tokenization

## Project 4.3: Tokenization Comparison Study

Compare three tokenization strategies:

1. character tokenizer
2. whitespace tokenizer
3. a library tokenizer, if available

Use the same small corpus for all three.

### Required Measurements

Measure:

- vocabulary size
- average sequence length
- median sequence length
- maximum sequence length
- tokens per character
- tokens per word
- unknown-token rate, if applicable
- examples with the largest length difference

### Required Analysis

Write an analysis that answers:

- Which tokenizer creates the longest sequences?
- Which tokenizer creates the largest vocabulary?
- Which tokenizer handles rare words best?
- Which tokenizer handles code best?
- Which tokenizer preserves whitespace best?
- Which tokenizer would be most expensive to train with?
- Which tokenizer would you choose for a tiny educational model, and why?

Add assertions to the measurement code so each tokenizer reports non-empty outputs, sequence lengths are positive for non-empty text, and every example appears in the comparison table.

### Required Examples

Include tokenization output for:

- an ordinary sentence
- a rare technical word
- a short Python function
- a sentence with repeated spaces
- a sentence with non-English text

## Project 4.4: Leakage Audit

Build a leakage audit tool for a toy dataset.

### Required Checks

Implement:

- duplicate IDs
- exact duplicate text
- normalized duplicate text
- duplicate text across splits
- source document appearing across splits
- target string appearing inside prompt, for supervised examples

### Toy Dataset

Create a toy dataset with deliberate problems:

- one exact duplicate
- one duplicate with different whitespace
- one source document split across train and validation
- one prompt that includes its answer
- one repeated ID

The tool should find each issue and print a clear warning.

### Required Report

For each issue, report:

```text
Issue:
Examples affected:
Why it matters:
Suggested fix:
```

## Project 4.5: Collator and Batch Inspector

Build a collator that turns tokenized examples into padded batches.

### Required Functionality

The collator should return:

- `input_ids`
- `labels`
- `attention_mask`
- `padding_fraction`

It should support:

- configurable pad token ID
- configurable ignore index
- dynamic padding to the longest sequence in the batch
- optional fixed-length padding

Add tests and assertions for:

- batch tensors have consistent first dimension
- `input_ids`, `labels`, and `attention_mask` have compatible shapes
- ignored label positions use the configured ignore index
- attention mask values are 0 or 1
- padding fraction is between 0 and 1

### Tiny Batch Test

Use:

```text
example A: [10, 20, 30, 40]
example B: [50, 60]
```

Print the full batch and verify by hand:

- input IDs are padded correctly
- attention mask marks real tokens
- labels are shifted correctly
- ignored positions use `-100`
- shapes are correct

### Required Report

Explain:

- how padding differs from ignored loss positions
- why attention masks do not replace label masking
- how dynamic padding improves efficiency
- what could go wrong if a collator silently broadcasts tensors

## Project 4.6: Mini Data Card and Release Checklist

Prepare a mini release package for one of your toy datasets.

Include:

- dataset card
- schema file
- example records
- split report
- tokenizer report
- known limitations
- leakage audit result
- reproduction command

The goal is to practice treating a dataset as a real artifact. A future reader should be able to understand what the dataset is, how it was built, and what it should not be used for.
