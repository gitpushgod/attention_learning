# 04.3 Datasets, Splits, and Leakage

## Purpose

Evaluation only means something if the held-out data is truly held out.

This sounds simple, but it is one of the most common ways machine learning projects fool themselves. A model can appear to generalize because the validation set contains duplicates, near-duplicates, answers hidden in prompts, future information, or examples from the same source as the training data.

Splitting is not an administrative detail. It is experimental design.

## The Three Standard Splits

Use:

```text
train:      updates model parameters
validation: guides development choices
test:       final evaluation
```

Training data is allowed to influence weights. Validation data is allowed to influence human choices: learning rate, architecture, filtering rules, stopping point, prompt format, and so on. Test data should be used sparingly, ideally once at the end.

If you repeatedly check the test set and adapt your system, the test set becomes part of the development loop. It is no longer a clean final measurement.

## A Concrete Example

Suppose you have 1,000 question-answer examples.

A random split might produce:

```text
train: 800 examples
val:   100 examples
test:  100 examples
```

That looks fine until you discover many questions came from the same source documents. If a training example asks:

```text
What is the derivative of x^2?
```

and a validation example asks:

```text
Explain why the derivative of x^2 is 2x.
```

the validation example may be much easier than a genuinely new topic. Random splitting by row ignored the fact that examples were grouped by source concept.

## Split Units

Before splitting, decide the split unit.

Possible split units:

- individual row
- document
- conversation
- user
- problem
- source repository
- timestamp
- topic
- benchmark family

The split unit should match the generalization question.

If you want to know whether a model generalizes to new users, split by user. If you split by row, examples from the same user can appear in both train and validation. If you want to know whether a code model generalizes to unseen repositories, split by repository. If you split by file, near-duplicate files from the same repo can leak.

## Leakage

Leakage means the model gets information it should not have for the evaluation claim being made.

Examples:

- validation examples duplicated in training
- near-duplicates across train and validation
- future data used in a time-sensitive task
- target hidden in an input feature
- answer included in the prompt
- same user appears in train and test when evaluating new-user generalization
- same source document appears across splits
- preprocessing computes statistics over the full dataset before splitting
- benchmark examples appear in pretraining data
- language model attends to future tokens because of a mask bug

Leakage is not always malicious or obvious. It often comes from reasonable-looking preprocessing done in the wrong order.

## Preprocessing Before or After Splitting?

Some operations should happen before splitting:

- parsing
- schema validation
- removing exact duplicate raw records, if duplicates are accidental globally
- assigning stable IDs
- grouping related records

Some operations usually need care or should happen after splitting:

- normalization learned from data statistics
- vocabulary training
- feature scaling
- label balancing
- augmentation
- filtering based on target distribution

Example: if you train a tokenizer on the full dataset, including validation and test, the tokenizer has seen the held-out text distribution. For large language modeling this is often accepted when tokenizer training is treated as part of pretraining infrastructure, but for small controlled experiments you should be explicit about it. The key is not blind rule-following; the key is knowing what information crosses the boundary and whether that invalidates your claim.

## Exact Deduplication

Exact deduplication removes records that are byte-for-byte or normalized-string identical.

Example:

```text
"The model uses attention."
"The model uses attention."
```

Simple approach:

```text
normalized = lowercase(trim(collapse_whitespace(text)))
hash = sha256(normalized)
drop records with repeated hashes
```

Exact deduplication is fast and useful, but limited. It will not catch paraphrases, copied boilerplate with small edits, or the same content in a different format.

## Near-Duplicate Detection

Near-duplicates are examples that are not identical but share substantial content.

Example:

```text
A: "Gradient descent updates parameters in the negative gradient direction."
B: "Gradient descent updates model parameters in the opposite direction of the gradient."
```

Common approaches:

- token n-gram overlap
- MinHash
- SimHash
- embedding similarity
- source-level grouping
- URL canonicalization
- document fingerprinting

Near-duplicate detection is especially important for language models because memorization can make evaluation misleading. The paper "Deduplicating Training Data Makes Language Models Better" studies how duplicated data affects language model training and memorization.

Reference: https://arxiv.org/abs/2107.06499

## Contamination

Contamination is leakage between training data and evaluation benchmarks. For large language models, contamination is difficult because pretraining corpora are huge and web-scraped benchmarks may appear online.

Contamination can produce inflated benchmark scores. If a benchmark's exact questions or solutions appear in pretraining, high performance may reflect memorization rather than task-solving ability.

Practical contamination checks include:

- exact matching benchmark examples against training data
- n-gram overlap checks
- searching for benchmark IDs or titles
- embedding retrieval from training corpus
- holding out known benchmark sources during collection
- building private evaluation sets

No check is perfect. The goal is to reduce risk and be honest about residual uncertainty.

## Temporal Splits

For tasks involving time, random splitting can be wrong.

Example:

```text
train: random news articles from 2020-2025
test:  random news articles from 2020-2025
```

This does not test future generalization. The model may use patterns from later articles to perform well on earlier-style examples.

A temporal split might be:

```text
train: articles before 2024-01-01
val:   articles from 2024
test:  articles from 2025
```

Temporal splits are harder because the distribution changes over time. That is the point. They measure a more realistic form of generalization.

## Group Splits

A group split keeps related examples together.

Examples:

- all examples from the same document go to one split
- all examples from the same user go to one split
- all files from the same repository go to one split
- all questions from the same exam go to one split

Group splits prevent subtle leakage. They also make split ratios messier because groups have different sizes. Accept the mess. A slightly uneven split is better than a clean-looking split that leaks.

## Label Leakage

Label leakage happens when the input contains the answer directly or indirectly.

Example:

```json
{
  "text": "Patient has diagnosis code E11.9 and symptoms...",
  "label": "diabetes"
}
```

If the diagnosis code directly encodes diabetes, the model can solve the task without learning from symptoms.

In language tasks, label leakage can be more mundane:

```text
Prompt: "Question: ... Answer: Paris"
Target: "Paris"
```

The answer is already in the prompt.

## Split Reports

Every dataset builder should produce a split report:

```text
Raw records: 10,000
Valid records: 9,730
Removed empty: 91
Removed too short: 44
Removed exact duplicates: 135

Train: 7,784 records
Val:     973 records
Test:    973 records

Train tokens: 3,912,884
Val tokens:     489,120
Test tokens:    491,007

Source distribution:
  docs: train 62%, val 61%, test 63%
  forum: train 25%, val 26%, test 24%
  synthetic: train 13%, val 13%, test 13%
```

A split report should make surprises visible. If all synthetic examples land in validation, your metric may not represent the training distribution. If the test set has much shorter examples, test loss may look artificially good.

## Practice

Create ten toy examples with source document IDs:

```text
doc_a: ex_1, ex_2, ex_3
doc_b: ex_4, ex_5
doc_c: ex_6, ex_7, ex_8
doc_d: ex_9, ex_10
```

Do two splits:

1. random by row
2. grouped by document

Then answer:

- Which split has lower leakage risk?
- Which split has messier ratios?
- Which split better tests generalization to new documents?

Next, intentionally add one duplicate across train and validation and detect it with hashing.

## Project Checkpoint

Add exact deduplication and split reporting to your dataset builder. Include:

- stable example IDs
- split assignment saved to disk
- duplicate count
- token count by split
- source distribution by split
- at least one leakage check
- a short explanation of the split unit you chose
