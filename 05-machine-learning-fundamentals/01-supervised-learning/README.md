# 05.1 Supervised Learning

## Purpose

Supervised learning is the setting where examples provide both inputs and targets. The model sees an input, makes a prediction, compares that prediction with the target, and updates its parameters to reduce future error.

The simplest version is:

```text
x -> model -> y_hat
```

where:

```text
x     = input
y     = target
y_hat = prediction
```

Training asks:

```text
How should the model parameters change so y_hat becomes closer to y?
```

## The Core Loop

```text
input
-> model
-> prediction
-> loss
-> gradient
-> parameter update
-> new prediction
```

Each part has a job.

The input carries information. The model transforms that information into a prediction. The loss converts the prediction error into one scalar number. Backpropagation computes how each parameter contributed to that scalar. The optimizer changes parameters.

If one part is wrong, training can fail even if the others are correct.

## Terms

- feature: an input value used by the model
- target: the value the model should predict
- label: often used for categorical targets
- prediction: the model output
- loss: scalar training signal derived from prediction and target
- parameter: learned value inside the model
- example: one input-target pair
- dataset: collection of examples
- distribution: the process or population examples come from

Example:

```text
Task: predict house price

features:
  square feet
  bedrooms
  neighborhood
  year built

target:
  sale price

prediction:
  model's estimated sale price

loss:
  squared difference between predicted and actual price
```

## Supervision Means a Training Signal Exists

Supervised learning does not require the target to be a human-written label. It requires a target signal.

Examples:

- image -> class label
- email -> spam/not spam
- text -> sentiment label
- user features -> probability of churn
- prompt -> desired answer
- token prefix -> next token

Language modeling is supervised in an important sense: the previous tokens are the input, and the next token is the target. The dataset creates its own labels by shifting text.

Example:

```text
tokens: [The, cat, sat]

input:  [The, cat]
target: [cat, sat]
```

The model is trained to predict the next token at each position.

## Classification

Classification predicts a category.

Binary classification:

```text
email -> spam or not_spam
```

Multiclass classification:

```text
image -> cat, dog, truck, airplane, ...
```

The model often outputs logits:

```text
logits = [2.1, -0.4, 0.7]
```

Logits are raw scores, not probabilities. Softmax converts them into probabilities:

```text
probabilities = softmax(logits)
```

Training commonly uses cross-entropy loss, which rewards high probability on the correct class.

## Regression

Regression predicts a number.

Examples:

- house features -> price
- weather readings -> tomorrow's temperature
- model size and tokens -> expected validation loss

The model output is usually a continuous value:

```text
y_hat = 412000.0
```

Common losses include mean squared error and mean absolute error.

Mean squared error:

```text
MSE = mean((prediction - target)^2)
```

Squaring makes large errors matter more. That can be good if large mistakes are especially costly, but it can also make the model sensitive to outliers.

## Generalization

The goal is not to memorize training data. The goal is to perform well on future examples from the same task distribution, or from a deliberately broader distribution.

Training performance answers:

```text
Can the model fit examples it has seen?
```

Validation performance answers:

```text
Does the model appear to work on held-out examples?
```

These are different questions. A model can memorize training data and fail on validation data.

## Distribution Shift

Supervised learning assumes the training and future data are related. If that relationship breaks, performance can collapse.

Example:

```text
Train: formal product reviews
Deploy: short slang-heavy social media posts
```

Even if labels are the same, the input distribution changed.

Common shifts:

- new vocabulary
- new user population
- new time period
- new geography
- new file format
- new label policy
- adversarial or low-quality inputs

Distribution shift is one reason error analysis matters. A single average metric may hide that a model works on familiar cases and fails on the cases you care about.

## The Dataset Defines the Task

A task description like "answer questions" is too vague. The dataset defines what that means.

Consider two datasets:

```text
Dataset A:
  short factual questions with one-sentence answers

Dataset B:
  multi-step math problems requiring derivations
```

Both are question-answering datasets, but they teach different behavior. The target style, length, reasoning depth, and domain all come from the examples.

Before training, inspect examples and ask:

- What behavior does this dataset reward?
- What behavior does it omit?
- What shortcuts are available?
- Are targets consistent?
- Are there contradictory labels?
- Are difficult cases represented?

## Practice

Write three supervised learning datasets:

1. one classification dataset
2. one regression dataset
3. one language-modeling dataset

For each, specify:

- input
- target
- prediction type
- loss function
- evaluation metric
- likely leakage risk

## Project Checkpoint

Build a tiny supervised dataset and describe:

- features
- targets
- split method
- baseline
- loss
- metric
- what generalization claim the validation set supports
