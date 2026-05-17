# 05.4 Error Analysis

## Purpose

Scores tell you that something failed. Error analysis tells you what to fix.

A metric is a dashboard light. Error analysis is opening the hood. If validation accuracy drops, you still need to know whether the issue is class imbalance, label noise, truncation, out-of-domain data, a broken preprocessing step, a threshold problem, or a model capacity problem.

Good error analysis turns vague dissatisfaction into specific hypotheses.

## Start With a Table of Mistakes

Create a table like this:

```text
id | input | target | prediction | confidence | error type | notes
```

For language or instruction tasks:

```text
id | prompt | expected behavior | model output | failure mode | notes
```

Do not only inspect random errors. Also inspect:

- high-confidence wrong predictions
- low-confidence correct predictions
- examples near the decision threshold
- minority class examples
- very short inputs
- very long inputs
- malformed inputs
- out-of-domain inputs
- examples from each data source

The goal is to discover clusters. A single weird mistake may not justify a change. A repeated pattern does.

## Common Error Types

### Label Noise

The target is wrong or inconsistent.

Example:

```text
text: "This was the best purchase I made all year."
label: negative
```

If labels are noisy, a larger model may memorize noise better. The fix may be label cleanup, clearer annotation guidelines, or robust evaluation, not a bigger network.

### Ambiguous Inputs

The input does not contain enough information.

Example:

```text
"It was fine."
```

Without context, sentiment may be ambiguous. The model cannot recover information that is not present.

### Feature or Tokenization Failure

Important information is lost before the model sees it.

Examples:

- code indentation removed
- long answer truncated
- rare biomedical term mapped to `<unk>`
- HTML boilerplate dominates the input
- table structure flattened into confusing text

If preprocessing destroys signal, model changes are downstream patches.

### Distribution Shift

The validation or deployment examples differ from training.

Examples:

- training uses formal writing, deployment uses slang
- training examples are short, deployment examples are long
- training data is English, deployment includes mixed languages
- training code is Python, deployment code is JavaScript

The fix may require data collection, domain adaptation, or separate evaluation slices.

### Threshold Error

The model's scores are useful, but the decision threshold is wrong.

Example:

```text
positive if score >= 0.5
```

For imbalanced data, `0.5` may be a poor threshold. Adjusting the threshold can improve recall or precision without retraining.

### Capacity or Optimization Failure

The model cannot fit the pattern, or training did not find good parameters.

Signs:

- training loss remains high
- one-batch overfit test fails
- gradients are zero or exploding
- learning rate is inappropriate
- model is too simple for the task

Do not assume this is the issue until simpler data and pipeline explanations have been checked.

## Overfitting and Underfitting

Underfitting:

```text
training loss poor
validation loss poor
```

The model is not fitting the training data. Possible causes:

- model too weak
- learning rate too low or too high
- training bug
- features insufficient
- labels too noisy
- not enough training steps

Overfitting:

```text
training loss improves
validation performance stalls or worsens
```

The model is fitting training-specific patterns that do not generalize. Possible fixes:

- more data
- better data diversity
- regularization
- early stopping
- smaller model
- stronger augmentation
- deduplication
- leakage checks

## Slice-Based Evaluation

Overall metrics can hide failures. Slice the validation set by meaningful attributes.

Possible slices:

- class
- source
- language
- input length
- output length
- topic
- difficulty
- time period
- user group
- file type
- presence of code
- presence of math

Example:

```text
overall accuracy: 88%

short examples: 94%
long examples: 61%
```

The overall score hides a long-context problem.

## Confidence Analysis

For classifiers, inspect confidence.

High-confidence mistakes are especially important:

```text
target: positive
prediction: negative
confidence: 0.99
```

These can indicate:

- mislabeled data
- spurious shortcut
- distribution shift
- severe model misunderstanding

Low-confidence correct predictions also matter. They may be fragile and flip under small changes.

## Language Model Error Analysis

For generative models, one scalar score is rarely enough. Inspect outputs for:

- factual errors
- reasoning gaps
- unsupported claims
- instruction following failures
- format failures
- verbosity mismatch
- missing caveats
- unsafe behavior
- hallucinated citations
- arithmetic errors
- tool-use mistakes

For each failure, ask:

```text
Did the prompt specify the requirement?
Did the training data teach this behavior?
Did decoding settings contribute?
Would retrieval or tools be needed?
Is the expected answer actually unambiguous?
```

## Experiment Planning

Every next experiment should target a specific failure hypothesis.

Weak experiment:

```text
Try a bigger model.
```

Stronger experiment:

```text
Long examples fail because the tokenizer/truncation pipeline removes the answer.
Increase max length, log truncation by field, and compare recall on long examples.
```

Good experiments have:

- hypothesis
- change
- metric
- evaluation slice
- expected outcome
- decision rule

Template:

```text
Hypothesis:
Change:
Metric:
Slice:
Expected result:
Decision if result improves:
Decision if result does not improve:
```

## Error Analysis Report

A useful report includes:

- headline metric
- baseline comparison
- confusion matrix or equivalent
- top error categories
- examples of each category
- slice metrics
- suspected root causes
- proposed next experiments
- risks or uncertainties

Do not write only "the model gets 84 percent." Write what the model is bad at and what you plan to do next.

## Practice

Create a table of ten wrong predictions and label the likely error type.

Use at least these categories:

- label noise
- ambiguous input
- preprocessing failure
- out-of-domain input
- threshold issue
- model capacity issue

Then choose the top two categories and propose one targeted experiment for each.

## Project Checkpoint

Write an error-analysis report for your linear classifier or tiny neural network.

Include:

- baseline score
- model score
- confusion matrix
- five high-confidence mistakes
- metrics by at least three slices
- two concrete next experiments
- what result would convince you to stop pursuing the current approach
