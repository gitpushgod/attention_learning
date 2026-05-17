# Module 5 Exercises

These exercises are meant to connect machine learning vocabulary to actual calculations and decisions. For every numerical exercise, show the intermediate values. For every conceptual exercise, give a concrete example.

## Section A: The ML Loop

1. Write the ML training loop in your own words using these terms: input, model, prediction, loss, gradient, optimizer, parameter.
2. Draw the loop as arrows from data to update.
3. Explain why the loss must be a scalar for ordinary backpropagation.
4. Explain why a model can reduce training loss without becoming useful on future examples.
5. Give one example where a low training loss is actually suspicious.

## Section B: Inputs, Targets, and Predictions

For each task, identify the input, target, prediction type, and likely loss.

1. Email spam detection.
2. House price prediction.
3. Sentiment analysis.
4. Next-token prediction.
5. Predicting whether a generated answer is preferred over another answer.

Then answer:

- Which tasks are classification?
- Which tasks are regression?
- Which tasks have structured or sequence outputs?

## Section C: Splits and Leakage

1. Split ten toy examples into train, validation, and test.
2. Add a duplicate validation example to training and explain why that is leakage.
3. Give one leakage example for tabular data.
4. Give one leakage example for language modeling.
5. Explain why causal masking prevents one kind of leakage.
6. Explain why preprocessing on the full dataset before splitting can leak information.
7. Give an example where splitting by row is wrong and splitting by group is better.

## Section D: Baselines

For a binary classification dataset with:

```text
90 negative examples
10 positive examples
```

1. Build a majority-class baseline.
2. Compute its accuracy.
3. Compute its recall for the positive class.
4. Explain why the accuracy is misleading.

For regression targets:

```text
[10, 12, 13, 100]
```

5. Compute the mean baseline.
6. Compute the median baseline.
7. Which baseline is more robust to the outlier?

For language modeling:

8. Describe a unigram baseline.
9. Describe a bigram baseline.
10. Explain why a transformer should beat both on long-range dependencies.

## Section E: Metrics

Given:

```text
TP = 14
FP = 6
TN = 70
FN = 10
```

Compute:

1. accuracy
2. precision
3. recall
4. F1

Then answer:

5. Which error type is larger: false positives or false negatives?
6. If false negatives are twice as costly, what metric would you emphasize?
7. Why might cross-entropy improve while F1 stays flat?

## Section F: Linear Models

Compute:

```text
x = [[2, -1]]

W = [[1, 3, 0],
     [4, 2, 5]]

b = [5, -2, 1]
```

1. What is the shape of `x`?
2. What is the shape of `W`?
3. What is `x @ W`?
4. What is `x @ W + b`?
5. Which output logit is largest?
6. Convert the logits to probabilities with softmax.

Explain why the logits are allowed to be negative even though probabilities are not.

## Section G: Nonlinear Networks

1. Explain why stacking linear layers without nonlinearities is still linear.
2. Show the algebra for two stacked linear layers.
3. Compute `ReLU([-3, 0, 2, 5])`.
4. Compute `sigmoid(0)` and explain why it equals `0.5`.
5. Explain why ReLU can represent piecewise-linear functions.
6. Explain why a hidden layer can be interpreted as learned features.

## Section H: Embeddings

Suppose:

```text
vocab_size = 1000
embedding_dim = 64
```

1. How many parameters are in the embedding table?
2. What is the output shape for `input_ids` of shape `(batch=8, sequence=32)`?
3. If token ID `17` appears three times, does it retrieve the same embedding each time before contextual layers?
4. Why are embeddings useful for token IDs but not sufficient by themselves for language understanding?

## Section I: Overfitting and Underfitting

For each training pattern, label it as underfitting, overfitting, or healthy learning.

1. Training loss high, validation loss high.
2. Training loss low, validation loss high.
3. Training loss decreases, validation loss decreases, then both flatten.
4. Training loss decreases, validation loss decreases, then validation loss rises.

Then answer:

- What would you try for underfitting?
- What would you try for overfitting?
- Why is one-batch overfitting a debugging tool rather than a final goal?

## Section J: Error Analysis

Create a table of ten wrong predictions:

```text
id | input | target | prediction | confidence | error type | proposed fix
```

Use at least five error types:

- label noise
- ambiguous input
- preprocessing failure
- out-of-domain example
- threshold issue
- capacity issue
- data leakage suspicion

Then choose two error categories and propose a targeted experiment for each.

Each experiment should include:

- hypothesis
- change
- metric
- evaluation slice
- expected outcome
