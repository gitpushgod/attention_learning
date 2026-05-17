# Module 2: Linear Algebra, Calculus, and Probability

## Goal

Build the math foundation needed to reason about AI systems from first
principles.

This module is not meant to be a symbolic math speedrun. It is meant to make the
math visible. You should be able to look at a tensor operation, a loss function,
or a training update and explain what is happening numerically.

By the end, you should be able to:

- track tensor shapes through model code
- compute dot products, matrix multiplications, and cosine similarity by hand
- explain what a derivative means in plain language
- use the chain rule on a small composed function
- manually compute a gradient descent update
- turn logits into probabilities with softmax
- compute cross-entropy from a correct-class probability
- recognize common numerical stability problems

## Submodules

- [02.1 Linear Algebra for AI](01-linear-algebra/README.md)
- [02.2 Calculus and Gradients](02-calculus-gradients/README.md)
- [02.3 Probability and Information](03-probability-information/README.md)
- [02.4 Numerical Stability](04-numerical-stability/README.md)

## How to Study This Module

Do not only read the formulas. For every formula:

1. Write down the input values.
2. Write down the shapes if arrays are involved.
3. Compute a tiny example by hand.
4. Explain what the result means in one sentence.
5. Then implement the same operation in code.

The point is not memorization. The point is to connect:

```text
math formula -> numbers on paper -> tensor code -> model behavior
```

## Linear Algebra

Linear algebra describes how arrays of numbers are structured and combined.

Core objects:

- scalar: one number
- vector: ordered list of numbers
- matrix: 2D table of numbers
- tensor: general multi-axis array

Core operations:

- elementwise operations
- reductions
- dot product
- matrix multiplication
- transpose
- norm
- cosine similarity

AI interpretation:

- embeddings are vectors
- batches are stacked examples
- layers are parameterized transformations
- attention scores are dot products
- logits are unnormalized score vectors

Key habit:

```text
Always write shapes.
```

Example:

```text
X: (batch, features)
W: (features, outputs)
Y = X @ W: (batch, outputs)
```

If the inner dimensions do not match, the multiplication is not valid.

## Calculus

Calculus describes how outputs change when inputs change.

Training uses gradients.

You need to understand:

- derivative: local rate of change for one variable
- gradient: collection of derivatives for many parameters
- chain rule: how changes propagate through composed functions
- optimization: changing parameters to reduce loss

Core update:

```text
parameter = parameter - learning_rate * gradient
```

The gradient points toward increasing loss. Gradient descent subtracts it to move
toward lower loss.

The chain rule is the bridge from simple derivatives to neural networks:

```text
x -> z -> loss

d loss / d x = d loss / d z * d z / d x
```

That multiplication of local effects is the core of backpropagation.

## Probability

Language models output probability distributions.

At each generation step, a language model assigns probabilities to possible next
tokens:

```text
P("cat") = 0.12
P("sat") = 0.05
P(".")   = 0.03
...
```

Key concepts:

- probability distribution
- random variable
- expectation
- logits
- softmax
- entropy
- cross-entropy
- likelihood
- sampling
- calibration

Important connection:

```text
logits -> softmax -> probabilities -> cross-entropy loss
```

Cross-entropy rewards the model for assigning high probability to the correct
answer and punishes it for assigning low probability to the correct answer.

## Loss Functions

A loss function turns model behavior into a scalar optimization target.

Common losses:

- mean squared error
- binary cross-entropy
- multiclass cross-entropy
- contrastive losses
- policy-gradient objectives

First-principles question:

```text
What behavior receives lower loss?
```

If you can answer that, you can reason about what training is encouraging.

## Numerical Stability

Numerical stability is about making math work on real hardware.

Common stability problems:

- overflow from large exponentials
- underflow from tiny numbers
- division by near-zero values
- subtracting similar large numbers
- unstable gradients
- low-precision rounding

Common stability tools:

- subtract max before softmax
- use log-sum-exp
- use stable framework losses
- clip gradients
- choose appropriate dtype
- avoid dividing by near-zero values

Numerical stability is not optional in real training. A formula can be correct on
paper and still fail in code.

## Running Example Across the Module

Tiny model:

```text
prediction = w * x
loss = (prediction - target)^2
```

With:

```text
w = 3
x = 2
target = 10
```

Forward pass:

```text
prediction = 3 * 2 = 6
loss = (6 - 10)^2 = 16
```

Derivative of loss with respect to prediction:

```text
d loss / d prediction = 2 * (prediction - target)
                       = 2 * (6 - 10)
                       = -8
```

Derivative of prediction with respect to weight:

```text
d prediction / d w = x = 2
```

Chain rule:

```text
d loss / d w = -8 * 2 = -16
```

Update with learning rate `0.1`:

```text
w = 3 - 0.1 * (-16)
  = 4.6
```

Interpretation:

The prediction was too low, so the gradient update increased `w`, which will
increase the next prediction.

## What Good Understanding Looks Like

You understand this module when you can explain statements like these without
hand-waving:

- `Q @ K.T` creates pairwise attention scores.
- A derivative is a local slope, not a global summary of the whole function.
- The chain rule multiplies local effects through a computation graph.
- Cross-entropy gets large when the correct class receives low probability.
- Softmax should subtract the max logit before exponentiating.
- Passing logits directly to a stable cross-entropy implementation is usually
  better than manually applying softmax first.

## Deliverables

Complete:

- [Module 2 Exercises](exercises.md)
- [Module 2 Projects](projects.md)
- [Supplemental Exercise 1: Math and Vectors in Code](../supplemental/exercises/01_math_and_vectors.md)

For each completed exercise, keep both:

- the final answer
- the intermediate steps that got you there
