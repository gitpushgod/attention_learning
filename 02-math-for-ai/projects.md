# Module 2 Projects

## Project 2.1: Math Notebook From Scratch

Create a notebook or script that demonstrates the core math operations in this
module using tiny, hand-checkable examples.

### Required Operations

Include:

- vector addition
- scalar multiplication
- dot products
- L2 norm
- cosine similarity
- matrix multiplication
- stable softmax
- cross-entropy
- gradient descent on a one-parameter model

### Required Explanation Style

For every operation, include four parts:

1. Inputs
2. Formula
3. Step-by-step calculation
4. Interpretation

Example format:

```text
Operation: dot product

Inputs:
a = [1, 2, 3]
b = [4, 5, 6]

Formula:
dot(a, b) = a_1*b_1 + a_2*b_2 + a_3*b_3

Calculation:
1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32

Interpretation:
The positive result means the vectors are aligned in a positive direction.
```

### Deliverable

Submit:

- the notebook or script
- printed outputs for each example
- short explanations for every operation
- a final reflection listing the three math ideas that now feel most useful for
  reading model code

## Project 2.2: Gradient Descent Visualizer

Train a tiny linear model using manually computed gradients.

Use:

```text
prediction = w * x + b
loss = (prediction - target)^2
```

Start with one training example:

```text
x = 2
target = 10
```

Choose initial values:

```text
w = 0
b = 0
```

### Required Derivation

Before writing the loop, derive:

```text
d loss / d prediction
d prediction / d w
d prediction / d b
d loss / d w
d loss / d b
```

Show the chain rule steps.

### Required Experiment

Run training with at least three learning rates:

- one too small
- one reasonable
- one too large

For each run, show:

- initial prediction
- initial loss
- loss over steps
- final prediction
- final loss
- final `w` and `b`

### Required Analysis

Write a short analysis answering:

- Why did `w` and `b` move up or down?
- What happened when the learning rate was too small?
- What happened when the learning rate was too large?
- How did the chain rule appear in the gradient calculation?
- How would this project change if there were many examples instead of one?

## Project 2.3: Stable Softmax and Cross-Entropy Lab

Build a small script that compares naive and stable probability code.

### Part A: Softmax

Implement:

```text
naive_softmax(logits)
stable_softmax(logits)
```

Test both on:

```text
[2, 1, 0]
[1000, 1001, 1002]
[-1000, -1001, -1002]
```

Explain what happens in each case.

### Part B: Cross-Entropy

Implement or call a stable cross-entropy calculation that accepts logits and a
target index.

Compare:

```text
manual softmax -> log -> negative
stable log-softmax / framework cross-entropy
```

Use at least one extreme-logit example.

### Deliverable

Submit:

- code
- output logs
- one paragraph explaining why stable implementations matter
- one paragraph explaining why production training code usually passes logits,
  not probabilities, into cross-entropy
