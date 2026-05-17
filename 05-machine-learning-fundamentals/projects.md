# Module 5 Projects

These projects should feel like miniature versions of real ML work: define the task, build baselines, train a model, evaluate it, inspect errors, and decide what to try next.

## Project 5.1: Baseline Lab

Build simple baselines for three toy tasks:

- binary classification
- regression
- next-token prediction

### Classification Baselines

Use a small dataset with class imbalance. Implement:

- majority-class baseline
- random baseline using class frequencies
- simple keyword baseline, if the input is text

Report:

- accuracy
- precision
- recall
- F1
- confusion matrix

Explain which baseline is strongest and why.

### Regression Baselines

Use a small numeric dataset. Implement:

- mean-value predictor
- median-value predictor
- group-mean predictor, if your examples have groups

Report:

- MAE
- MSE
- RMSE
- examples with the largest errors

Explain how outliers affect each baseline.

### Language Modeling Baselines

Implement:

- unigram baseline
- bigram baseline

The unigram baseline predicts tokens based only on overall frequency. The bigram baseline predicts based on the previous token.

Report:

- average negative log-likelihood
- perplexity
- examples where bigram improves over unigram
- examples where both fail

### Deliverables

- code
- tiny datasets
- metric calculations shown explicitly
- result tables
- explanation of what each baseline can and cannot learn
- short answer: "What score must a real model beat before I care?"

Add tests or assertions that:

- metric functions return expected values on a hand-computed example
- class counts match the dataset
- regression baselines produce one prediction per example
- language-model probability tables sum to 1 where applicable

## Project 5.2: Linear Classifier From Scratch

Build a small classifier using NumPy or PyTorch.

### Required Components

Include:

- synthetic dataset
- train/validation split
- linear layer
- logits
- softmax or cross-entropy
- optimizer
- accuracy metric
- confusion matrix

Add assertions for:

- feature tensor shape
- target tensor shape
- logits shape
- no overlap between train and validation IDs
- loss is finite during training

### Suggested Dataset

Create two-dimensional points:

```text
x = [x1, x2]
y = 1 if x1 + x2 > 0 else 0
```

This is linearly separable, so a linear classifier should work.

Then create a harder dataset:

```text
y = 1 if x1 * x2 > 0 else 0
```

This resembles XOR-like structure and is not solved well by one linear boundary.

### Required Analysis

For each dataset:

- plot or print example points
- describe the decision boundary
- train the model
- compare training and validation accuracy
- inspect at least five mistakes

### Deliverables

- training curve
- validation metric
- shape table
- learned weights
- error examples
- explanation of where linear classification succeeds and fails

## Project 5.3: Tiny Neural Network

Train a two-layer neural network on a synthetic task where a linear model struggles.

### Compare

Run experiments for:

- linear model
- two linear layers with no nonlinearity
- two-layer network with ReLU
- two-layer network with sigmoid or tanh
- different hidden sizes
- different learning rates

The "two linear layers with no nonlinearity" case is important. It should behave like a single linear model. This proves why nonlinearities matter.

### Required Experiment Table

Create a table:

```text
model | hidden size | activation | learning rate | train metric | val metric | notes
```

### Required Debugging Checks

Include:

- one-batch overfit test
- gradient norm logging
- parameter count
- train/validation curves
- at least one failed run and explanation

Add tests or assertions that:

- the model output shape matches the target shape or class count
- gradients are not all zero after backpropagation
- parameter count matches your manual calculation
- validation evaluation does not update parameters

### Deliverables

- code
- experiment table
- loss curves
- parameter counts
- explanation of why nonlinear networks can learn more complex functions
- recommendation for the best model and why

## Project 5.4: Evaluation and Error Analysis Report

Pick any small model from this module and write a real evaluation report.

### Required Sections

Include:

- task description
- dataset description
- split method
- baseline score
- model score
- metric definitions
- confusion matrix or equivalent
- slice metrics
- five high-confidence mistakes
- five representative ordinary mistakes
- likely root causes
- next experiments

Add assertions to the evaluation code where possible:

- number of predictions equals number of targets
- confusion matrix totals equal validation example count
- every reported slice has at least one example
- metric calculations use validation or test data, not training data

### Required Slices

Evaluate at least three slices:

- class
- input length
- source
- difficulty
- synthetic versus human-written
- in-domain versus out-of-domain

### Next Experiments

Propose at least three experiments. Each must include:

```text
Hypothesis:
Change:
Metric:
Slice:
Expected outcome:
Decision rule:
```

Weak:

```text
Try a bigger model.
```

Strong:

```text
Hypothesis: False negatives mostly occur on long examples because truncation removes key evidence.
Change: Increase max sequence length and log truncation rates.
Metric: Recall on examples longer than 200 tokens.
Expected outcome: Recall improves by at least 5 points on long examples.
Decision rule: Keep the change only if long-example recall improves without reducing overall F1 by more than 1 point.
```

## Project 5.5: From Metric to Product Decision

Create a scenario where two models have different tradeoffs.

Example:

```text
Model A: high precision, low recall
Model B: lower precision, higher recall
```

Write a decision memo explaining which model you would deploy under two different cost assumptions:

1. false positives are expensive
2. false negatives are expensive

Include:

- confusion matrices
- precision and recall
- cost assumptions
- recommendation
- risks

The goal is to learn that metrics are not abstract numbers. They encode choices about what kinds of mistakes matter.
