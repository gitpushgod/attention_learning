# Module 5: Machine Learning and Neural Network Fundamentals

## Submodules

- [05.1 Supervised Learning](01-supervised-learning/README.md)
- [05.2 Baselines and Metrics](02-baselines-metrics/README.md)
- [05.3 Linear Models and Neural Networks](03-linear-models-neural-nets/README.md)
- [05.4 Error Analysis](04-error-analysis/README.md)

## Goal

Build the ML foundation that sits between tensor programming and transformers.

Before attention and LLMs, you should understand what a model is, what training means, how evaluation works, and why neural networks are useful.

## The Smallest ML Loop

Machine learning is a feedback loop:

```text
data
-> model
-> prediction
-> loss
-> parameter update
-> better or worse model
```

The model does not "know" the task. It changes parameters because the objective rewards some behavior and punishes other behavior.

## Supervised Learning

In supervised learning, each example has an input and target:

```text
x -> y
```

Examples:

- email text -> spam/not spam
- house features -> price
- image -> class label
- prompt -> desired answer

The model learns a mapping from inputs to targets.

## Features, Labels, and Targets

Terms:

- feature: input value used by the model
- label or target: value the model should predict
- prediction: model output
- error: difference between prediction and target
- loss: scalar training signal derived from error

For LLMs, the target is often the next token.

## Train, Validation, and Test

Use separate splits:

- training set: used to update parameters
- validation set: used during development to compare choices
- test set: held back for final evaluation

If the same examples leak across splits, evaluation can look better than reality.

## Baselines

Always build a simple baseline.

Examples:

- predict the majority class
- predict the average value
- use nearest neighbor similarity
- use a bag-of-words classifier
- use a bigram language model

If a complex model cannot beat a simple baseline, the complex model has not earned its complexity.

## Evaluation Metrics

Common metrics:

- accuracy: fraction correct
- precision: how many predicted positives were actually positive
- recall: how many actual positives were found
- F1: balance of precision and recall
- mean squared error: regression error
- cross-entropy: probabilistic classification loss
- perplexity: exponentiated language-model loss

Metric choice defines what "better" means.

## Overfitting and Underfitting

Underfitting:

- model is too weak
- training loss is poor
- validation loss is poor

Overfitting:

- model memorizes training data
- training loss improves
- validation performance stalls or worsens

Good engineering tracks both training and validation behavior.

## Linear Models

A linear model computes:

```text
y = x @ W + b
```

This is the core operation inside many neural network layers.

Linear models are limited but extremely useful for understanding:

- weights
- bias
- logits
- loss
- gradients
- optimization

## Neural Networks

A neural network stacks parameterized transformations and nonlinearities:

```text
input
-> linear layer
-> nonlinearity
-> linear layer
-> prediction
```

Without nonlinearities, stacking linear layers is still just one linear function.

Common nonlinearities:

- ReLU
- GELU
- sigmoid
- tanh
- SiLU

## Embeddings as Learned Tables

An embedding layer maps an integer ID to a vector.

Examples:

- token ID -> token vector
- user ID -> user vector
- item ID -> item vector

This is a learned lookup table.

Transformers start with embeddings.

## Optimization

Training adjusts parameters to reduce loss.

Important concepts:

- learning rate
- gradient
- optimizer
- batch size
- epoch
- regularization
- early stopping

First-principles question:

"Which parameter change would reduce the loss on future examples?"

## Classification vs Regression

Classification:

- target is a category
- output is often logits over classes
- common loss is cross-entropy

Regression:

- target is a number
- output is usually a continuous value
- common loss is mean squared error

Language modeling is classification over a vocabulary at each token position.

## Data Leakage

Data leakage means the model or evaluation sees information it should not have.

Examples:

- train examples duplicated in validation
- target value hidden inside a feature
- future information used in a time-series problem
- language model attending to future tokens during training

Causal masking is one transformer-specific anti-leakage tool.

## Error Analysis

Do not stop at one score.

Inspect:

- false positives
- false negatives
- high-confidence wrong predictions
- examples with missing data
- examples from minority classes
- long or unusual inputs
- distribution shifts

Error analysis tells you what to fix next.

## Bridge to Transformers

Transformers are not separate from ML fundamentals.

They still use:

- data splits
- baselines
- learned parameters
- losses
- gradients
- optimizers
- train/validation evaluation
- overfitting checks
- error analysis

The architecture is more complex, but the learning loop is the same.
