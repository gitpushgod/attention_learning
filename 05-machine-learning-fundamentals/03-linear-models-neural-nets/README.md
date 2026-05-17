# 05.3 Linear Models and Neural Networks

## Purpose

Neural networks are built from simpler pieces. Linear models are the best starting point because they expose the core ideas: parameters, matrix multiplication, logits, loss, gradients, and optimization.

A transformer is more complex than a linear model, but it still contains many linear layers. If `y = x @ W + b` feels mysterious, transformer MLPs, attention projections, and output heads will also feel mysterious.

Reference: the online Deep Learning book by Goodfellow, Bengio, and Courville is a useful companion for fundamentals: https://www.deeplearningbook.org/

## Linear Layer

A linear layer computes:

```text
y = x @ W + b
```

Shapes:

```text
x: (batch, input_features)
W: (input_features, output_features)
b: (output_features)
y: (batch, output_features)
```

Example:

```text
x = [[1, 2]]

W = [[3, 4, 5],
     [6, 7, 8]]

b = [10, 20, 30]
```

Compute:

```text
x @ W = [
  1*3 + 2*6,
  1*4 + 2*7,
  1*5 + 2*8
]
= [15, 18, 21]
```

Add bias:

```text
y = [25, 38, 51]
```

That is a linear layer. The same operation scales to thousands of features and millions of examples.

## What the Weights Mean

In a linear model, each output is a weighted sum of inputs.

For one output:

```text
y = x_1 w_1 + x_2 w_2 + ... + x_n w_n + b
```

If `w_i` is positive, increasing `x_i` increases the output. If `w_i` is negative, increasing `x_i` decreases the output. If `w_i` is near zero, the feature has little direct influence on that output.

This interpretation becomes less direct in deep networks, but the local operation remains the same.

## Linear Classification

For classification, a linear layer often produces logits:

```text
logits = x @ W + b
```

If there are three classes:

```text
logits = [2.4, -0.1, 0.8]
```

The largest logit corresponds to the predicted class before softmax. Cross-entropy training pushes the correct class logit up relative to the others.

## Why Linear Models Are Limited

A linear classifier creates linear decision boundaries. In two dimensions, that means lines. In higher dimensions, it means hyperplanes.

Some problems are not linearly separable.

Classic example: XOR.

```text
x1 x2 | y
0  0  | 0
0  1  | 1
1  0  | 1
1  1  | 0
```

No single straight line separates the positive and negative cases. A neural network with a hidden layer and nonlinearity can represent this pattern.

## Stacking Linear Layers Without Nonlinearities

If you stack two linear layers:

```text
h = x @ W1 + b1
y = h @ W2 + b2
```

Substitute:

```text
y = (x @ W1 + b1) @ W2 + b2
  = x @ (W1 @ W2) + (b1 @ W2 + b2)
```

This is still one linear transformation. The network got deeper, but not more expressive in the way we need.

Nonlinearities are what let stacked layers represent more complex functions.

## Nonlinearities

Common choices:

- ReLU
- sigmoid
- tanh
- GELU
- SiLU

ReLU:

```text
ReLU(x) = max(0, x)
```

It keeps positive values and clips negative values to zero.

Sigmoid:

```text
sigmoid(x) = 1 / (1 + exp(-x))
```

It maps values to `(0, 1)`, which is useful for probabilities but can saturate for very large positive or negative inputs.

GELU and SiLU are smoother nonlinearities commonly used in modern neural networks. Transformer feed-forward blocks often use GELU or SiLU variants.

## A Two-Layer Network

A minimal neural network:

```text
h = activation(x @ W1 + b1)
y = h @ W2 + b2
```

Shapes:

```text
x:  (batch, input_features)
W1: (input_features, hidden_features)
b1: (hidden_features)
h:  (batch, hidden_features)
W2: (hidden_features, output_features)
b2: (output_features)
y:  (batch, output_features)
```

The hidden layer creates learned intermediate features. Instead of hand-designing every feature, the network learns transformations that help reduce the loss.

## Embeddings

An embedding is a learned lookup table from IDs to vectors.

```text
embedding_table: (vocab_size, embedding_dim)
input_ids:       (batch, sequence)
output:          (batch, sequence, embedding_dim)
```

If:

```text
input_ids = [4, 9, 4]
```

then the embedding layer returns rows:

```text
embedding_table[4]
embedding_table[9]
embedding_table[4]
```

The same token ID always retrieves the same vector before contextual layers. In a transformer, later layers make the representation contextual, meaning the representation of a token can depend on surrounding tokens.

## Output Heads

For language modeling, the model eventually produces logits over the vocabulary:

```text
hidden: (batch, sequence, d_model)
W_out:  (d_model, vocab_size)
logits: (batch, sequence, vocab_size)
```

At each position, the model predicts a distribution over the next token.

This is just another linear layer applied to each position.

## Parameter Counting

Counting parameters makes model size concrete.

Linear layer:

```text
input_features * output_features + output_features
```

The first term is weights. The second is bias.

Embedding layer:

```text
vocab_size * embedding_dim
```

Example:

```text
vocab_size = 50,000
embedding_dim = 768

embedding parameters = 50,000 * 768 = 38,400,000
```

Embeddings can be a large fraction of smaller language models.

## Practice

Compute one linear layer by hand:

```text
x = [[2, -1]]
W = [[1, 3],
     [4, 2]]
b = [5, -2]
```

Then apply ReLU to the result.

Answer:

- What is `x @ W`?
- What is `x @ W + b`?
- What is `ReLU(x @ W + b)`?
- Which values are clipped?

## Project Checkpoint

Train a two-layer neural network on a synthetic dataset and compare it with a linear model.

Your report should include:

- dataset description
- model equations
- parameter counts
- training loss curves
- validation metrics
- one example where the linear model fails
- explanation of how the nonlinear model improves
