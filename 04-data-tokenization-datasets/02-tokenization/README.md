# 04.2 Tokenization

## Purpose

Models do not consume raw strings. They consume token IDs.

Tokenization is the mapping:

```text
text -> tokens -> token IDs
```

For example:

```text
"Gradient descent works."
-> ["Gradient", " descent", " works", "."]
-> [98564, 35137, 4375, 13]
```

The exact tokens and IDs depend on the tokenizer. There is no universal answer. A tokenizer is a learned or designed interface between language and the model's embedding table.

## Why Tokenization Exists

Neural networks operate on numbers. For language, the usual first step is to map discrete pieces of text to integer IDs. Those IDs index rows in an embedding matrix:

```text
input_ids: [98564, 35137, 4375, 13]

embedding_table:
  row 0
  row 1
  ...
  row 98564 -> vector for token 98564
```

The model does not know that token `98564` is the word-like piece `"Gradient"` except through training. If that ID appears in similar contexts repeatedly, the corresponding embedding row and downstream weights become useful.

## Tokenization Levels

### Character Tokenization

Character tokenization splits text into characters:

```text
"cat" -> ["c", "a", "t"]
```

Advantages:

- tiny vocabulary
- no unknown words for ordinary text
- easy to implement

Disadvantages:

- long sequences
- harder for the model to build word-level meaning
- inefficient for long-context models

Character tokenization is excellent for learning, but usually not the best production choice for large language models.

### Byte Tokenization

Byte tokenization operates on raw bytes rather than characters. This matters because Unicode characters can use multiple bytes.

Advantages:

- can represent almost any input
- avoids unknown tokens for arbitrary byte sequences
- handles messy text robustly

Disadvantages:

- sequences can become long
- individual bytes may not align with human-readable characters
- debugging decoded output can be confusing

Byte-level approaches are common in modern tokenizers because real-world text is messy: emojis, accents, mixed scripts, unusual whitespace, corrupted encodings, and code all appear in training data.

### Word Tokenization

Word tokenization splits on words:

```text
"the model learned" -> ["the", "model", "learned"]
```

Advantages:

- intuitive
- shorter sequences than character tokenization
- easy to inspect

Disadvantages:

- huge vocabulary
- poor rare-word handling
- out-of-vocabulary problem
- language-specific rules
- punctuation and whitespace are tricky

If the tokenizer has never seen `"microdifferentiability"`, a word tokenizer may need an unknown token:

```text
"microdifferentiability" -> ["<unk>"]
```

That loses internal structure. The model cannot see `"micro"`, `"different"`, or `"ability"` as reusable pieces.

### Subword Tokenization

Subword tokenization is the dominant compromise. It breaks text into reusable pieces:

```text
"unbelievable" -> ["un", "believ", "able"]
```

or:

```text
"tokenization" -> ["token", "ization"]
```

The main idea is to keep frequent words or pieces as single tokens while decomposing rare words into smaller known units. This reduces the out-of-vocabulary problem without making every sequence as long as character tokenization.

Common subword families:

- byte pair encoding, often called BPE
- WordPiece
- unigram language model tokenization
- byte-level BPE

Reference for BPE in neural machine translation: https://arxiv.org/abs/1508.07909

## The Vocabulary-Length Tradeoff

Tokenizers trade vocabulary size against sequence length.

Small vocabulary:

- fewer embedding rows
- more reuse of pieces
- longer sequences
- more computation per document

Large vocabulary:

- more embedding rows
- shorter sequences
- more memory in the embedding/output layers
- more rare tokens with fewer training examples each

This is not just an efficiency issue. Sequence length affects what the model can attend to within a context window. If tokenizer A turns a document into 1,000 tokens and tokenizer B turns it into 1,600 tokens, tokenizer B consumes more of the model's context window for the same text.

## Special Tokens

Special tokens are tokens that do not come directly from ordinary text. They define structure.

Common special tokens:

- beginning of sequence
- end of sequence
- padding
- unknown
- separator
- mask
- system role marker
- user role marker
- assistant role marker
- tool call marker
- document boundary marker

Special tokens are part of the model contract. If a chat model was trained with a specific conversation template, then changing that template can degrade performance.

For example, a chat conversation might be serialized as:

```text
<|system|>
You are a helpful assistant.
<|user|>
Explain gradient descent.
<|assistant|>
Gradient descent is an optimization method...
<|end|>
```

The model learns not only from the words, but from the role markers and boundaries.

## Encode, Decode, and Round Trips

A tokenizer should provide:

```text
encode(text) -> list[int]
decode(list[int]) -> text
```

A basic test is round-trip behavior:

```text
decode(encode(text)) == text
```

Some tokenizers normalize text before encoding, so exact round trips may not always hold. They might normalize Unicode, collapse spaces, or apply lowercasing. If exact round trips do not hold, the tokenizer documentation should make that clear.

Test round trips on:

- ordinary English
- leading and trailing spaces
- repeated spaces
- newlines
- punctuation
- code
- emojis
- accented characters
- non-Latin scripts
- very long strings
- empty strings

## A Tiny Character Tokenizer

A character tokenizer is simple enough to build by hand.

Vocabulary:

```text
<pad> -> 0
<unk> -> 1
<bos> -> 2
<eos> -> 3
a     -> 4
b     -> 5
c     -> 6
...
```

Encoding:

```text
"cab" -> [2, 6, 4, 5, 3]
```

Decoding:

```text
[2, 6, 4, 5, 3] -> "cab"
```

You usually skip structural special tokens during decoding unless you are debugging.

## Tokenization Failure Modes

### Unknown Token Collapse

If many words map to `<unk>`, the model loses information.

```text
"BRCA1 mutation" -> ["<unk>", "<unk>"]
```

For a biomedical model, this is unacceptable. Important terms need representable pieces.

### Bad Whitespace Handling

Whitespace carries meaning in code and structured text.

```python
if x:
    y = 1
```

If a tokenizer or preprocessing step destroys indentation, a code model loses syntax.

### Overlong Sequences

A tokenizer that splits too finely can push examples beyond the context window. Long examples may be truncated, and truncation can remove the answer while keeping the prompt.

Example bug:

```text
prompt remains
answer is truncated
loss is computed on nonsense or missing target
```

### Special Token Drift

If training uses one format and inference uses another, the model receives a distribution shift.

Training:

```text
<user> question <assistant> answer
```

Inference:

```text
User: question
Assistant:
```

The strings may look equivalent to a human, but they are not equivalent token sequences.

### Mismatched Tokenizer and Model

A pretrained model's embedding matrix expects IDs from its tokenizer. If you feed IDs from a different tokenizer, the model may receive valid integers that mean the wrong things.

This is worse than an obvious crash. The code can run while the semantics are broken.

## Measuring a Tokenizer

For a dataset, report:

- vocabulary size
- average tokens per example
- median tokens per example
- 95th percentile token length
- maximum token length
- percentage truncated
- tokens per character
- tokens per word
- unknown-token rate, if applicable
- most common tokens
- examples with unusually high token counts

The "weirdest" examples are often the most useful. Inspect records with extreme token counts. They may reveal copied logs, base64 strings, tables, minified code, corrupted text, or repeated spam.

## Library Tokenizers

In real projects, you usually use an established tokenizer library. Hugging Face Tokenizers is a common implementation with support for normalizers, pre-tokenizers, models, trainers, post-processors, and decoders.

Reference: https://huggingface.co/docs/tokenizers/index

The conceptual pipeline is:

```text
normalization
-> pre-tokenization
-> tokenization model
-> post-processing
-> decoding
```

Each step can change text. If a tokenizer behaves unexpectedly, inspect each stage rather than treating the tokenizer as a black box.

## Practice

Tokenize the same sentence four ways:

```text
"Tokenization makes rare words manageable."
```

Use:

1. character tokens
2. whitespace word tokens
3. hand-written subword-like chunks
4. a library tokenizer, if available

Compare:

- number of tokens
- vocabulary assumptions
- whether rare words are preserved
- whether decoding can recover the original string

## Project Checkpoint

Build a character tokenizer with tests for:

- encode/decode round trips
- unknown characters
- empty strings
- special tokens
- padding
- batch encoding
- saving and loading the vocabulary
