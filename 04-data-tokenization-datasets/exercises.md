# Module 4 Exercises

These exercises are designed to make the data pipeline visible. When you answer, include intermediate artifacts: example records, token lists, split tables, and small printed batches. Data bugs hide when the pipeline is treated as invisible glue.

## Exercise 4.1: Identify the Example

For each source, write what one training example should be.

1. A directory of Markdown tutorial files.
2. A CSV with columns `question`, `answer`, `topic`, and `difficulty`.
3. A JSONL file where each line is a chat conversation.
4. A database table of user events.
5. A folder of code repositories.
6. A preference dataset with `prompt`, `chosen`, and `rejected`.

For each one, answer:

- What is the input?
- What is the target, if any?
- What metadata should be preserved?
- What should be the split unit?
- What leakage risk is most likely?

## Exercise 4.2: Write a Schema

Design a JSON schema-like description for an instruction-tuning record.

Required fields:

- `id`
- `messages`
- `source`
- `license`
- `created_at`

Then write three valid examples and three invalid examples. For each invalid example, explain which validation check should reject it.

Example failure categories:

- missing assistant message
- unknown role
- empty content
- duplicate ID
- missing source
- non-string content

## Exercise 4.3: Character Tokenizer by Hand

Build a vocabulary for:

```text
"aba cab"
```

Include:

- `<pad>`
- `<unk>`
- `<bos>`
- `<eos>`

Then encode:

```text
"cab"
"bad"
"aba cab"
```

Answer:

- Which characters become `<unk>`?
- What happens if you remove `<bos>` and `<eos>`?
- Why is decoding special tokens a design choice?

## Exercise 4.4: Compare Tokenization Levels

Tokenize this sentence at character, whitespace-word, and hand-written subword levels:

```text
"Tokenization makes microdifferentiability less mysterious."
```

Create a table:

```text
method | tokens | number of tokens | unknowns | notes
```

Then answer:

- Which method has the smallest vocabulary?
- Which method has the shortest sequence?
- Which method handles the rare word best?
- Which method would likely be easiest for a model to learn from?

## Exercise 4.5: Round-Trip Tests

Write round-trip tests for a tokenizer:

```text
decode(encode(text)) == text
```

Use:

- empty string
- leading space
- trailing space
- repeated spaces
- newline
- punctuation
- Python code with indentation
- emoji
- accented text
- multilingual text

If any case fails, decide whether it is acceptable normalization or a bug.

## Exercise 4.6: Split by Row Versus Split by Group

Create this toy dataset:

```text
doc_a: a1, a2, a3
doc_b: b1, b2
doc_c: c1, c2, c3
doc_d: d1, d2
```

Make two splits:

1. random by row
2. grouped by document

Report:

- train examples
- validation examples
- test examples
- whether any document appears in multiple splits
- which split better measures generalization to new documents

## Exercise 4.7: Exact Deduplication

Given:

```text
"The model uses attention."
"The model uses attention."
" the model uses attention "
"The model uses self-attention."
```

Deduplicate with:

1. exact byte matching
2. lowercase plus trim
3. lowercase plus trim plus whitespace collapse

For each method, list which records remain. Explain why normalization changes deduplication results.

## Exercise 4.8: Near-Duplicate Reasoning

These two examples are not exact duplicates:

```text
"Gradient descent updates parameters in the negative gradient direction."
"Gradient descent changes model weights by moving opposite the gradient."
```

Answer:

- Why does exact hashing fail?
- Would word overlap catch them?
- Would embedding similarity be more likely to catch them?
- When might removing near-duplicates be harmful?

## Exercise 4.9: Next-Token Shift

Given:

```text
tokens = [101, 102, 103, 104, 105]
```

Create:

```text
input_ids
labels
```

Then explain what the model sees and predicts at each position.

Now repeat with:

```text
tokens = [201, 202]
```

What happens if the sequence has only one token? What should the dataset builder do?

## Exercise 4.10: Padding and Ignored Labels

Build a batch from:

```text
example A input_ids: [10, 20, 30, 40]
example B input_ids: [50, 60]
```

Use pad token ID `0` and ignore index `-100`.

Produce:

- padded `input_ids`
- `attention_mask`
- shifted `labels`

Then answer:

- Which positions are real tokens?
- Which positions should be ignored by the loss?
- What bug happens if labels use pad token ID instead of `-100`?

## Exercise 4.11: Packing Boundaries

Pack these documents into blocks of length 6:

```text
doc A: [11, 12, 13]
doc B: [21, 22]
doc C: [31, 32, 33, 34]
```

Use `<eos> = 99`.

Answer:

- What are the packed blocks?
- Which transitions cross document boundaries?
- Should the loss include the token after `<eos>`?
- How would your answer change for pretraining versus evaluation?

## Exercise 4.12: Data Card

Write a data card for a toy dataset with:

- source
- purpose
- schema
- size
- preprocessing
- filters
- split method
- known limitations
- intended use
- not intended use
- privacy notes
- evaluation caveats

Then add one paragraph explaining what could go wrong if someone used the dataset outside its intended purpose.
