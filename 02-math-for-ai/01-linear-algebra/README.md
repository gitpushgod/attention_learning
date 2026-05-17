# 02.1 Linear Algebra for AI

## Purpose

Linear algebra is the language of tensor programs.

When you read model code, most lines are moving arrays through mathematical
operations. Linear algebra gives you the vocabulary to answer practical
questions:

- What shape is this value?
- Which dimensions are being combined?
- Which examples in the batch are independent?
- Which numbers are parameters learned by training?
- Which numbers are activations produced by the current input?

You do not need to become a pure mathematician before building models. You do
need enough fluency to track shapes, understand dot products, and recognize what
matrix multiplication is doing inside a layer.

## Core Objects

### Scalars

A scalar is one number.

```text
3
-0.7
12.5
```

In model code, a scalar might be:

- one loss value
- one learning rate
- one probability
- one logit
- one weight

Example:

```text
loss = 2.4
learning_rate = 0.001
```

### Vectors

A vector is an ordered list of numbers.

```text
[2, -1, 4]
```

The length of the vector is its dimension. The vector above has dimension 3.

In AI systems, vectors often represent objects:

- a word embedding
- an image patch embedding
- a user embedding
- a hidden state inside a transformer
- a row of logits over a vocabulary

The word "ordered" matters. These two vectors contain the same numbers, but they
are not the same vector:

```text
[2, -1, 4]
[4, -1, 2]
```

Each position has meaning because downstream operations expect a specific
coordinate layout.

### Matrices

A matrix is a 2D table of numbers.

```text
[[1, 2, 3],
 [4, 5, 6]]
```

This matrix has 2 rows and 3 columns, so its shape is:

```text
(2, 3)
```

In model code, a matrix might be:

- a batch of vectors
- a weight matrix in a linear layer
- attention scores between tokens
- token embeddings for one sequence

For example, if each row is one token embedding:

```text
tokens: (sequence_length, embedding_dim)
```

If there are 4 tokens and each embedding has 8 numbers:

```text
tokens: (4, 8)
```

### Tensors

A tensor is a general multi-axis array.

Scalars, vectors, and matrices are all special cases:

```text
scalar: shape ()
vector: shape (features)
matrix: shape (rows, columns)
tensor: shape (axis_0, axis_1, axis_2, ...)
```

Common AI tensor shapes:

```text
text batch:     (batch, sequence, embedding)
image batch:    (batch, channels, height, width)
attention:      (batch, heads, query_positions, key_positions)
logits:         (batch, sequence, vocabulary)
```

The numbers are important, but the axes are just as important. A tensor with
shape `(32, 128, 768)` is not self-explanatory until you know whether it means:

```text
(batch, sequence, embedding)
```

or something else.

## Core Operations

### Elementwise Operations

Elementwise operations apply independently to matching positions.

```text
[1, 2, 3] + [10, 20, 30] = [11, 22, 33]
```

Each position is handled separately:

```text
position 0: 1 + 10 = 11
position 1: 2 + 20 = 22
position 2: 3 + 30 = 33
```

Elementwise multiplication:

```text
[1, 2, 3] * [10, 20, 30] = [10, 40, 90]
```

In neural networks, nonlinearities like ReLU, sigmoid, and GELU are usually
elementwise functions.

### Reductions

A reduction collapses one or more axes into fewer values.

Examples:

```text
sum([2, 3, 5]) = 10
mean([2, 3, 5]) = 10 / 3
max([2, 3, 5]) = 5
```

In model code, reductions create:

- a total loss from per-example losses
- an average embedding from token embeddings
- a maximum logit for stable softmax
- a norm from squared vector components

The key question is: which axis is being reduced?

Example:

```text
x: (batch, features)
mean over features -> (batch)
mean over batch -> (features)
mean over both -> scalar
```

The same operation can mean different things depending on the axis.

### Dot Product

The dot product combines two same-length vectors into one scalar.

Formula:

```text
dot(a, b) = a_1 * b_1 + a_2 * b_2 + ... + a_n * b_n
```

Example:

```text
a = [1, 2, 3]
b = [4, 5, 6]

dot(a, b) = 1*4 + 2*5 + 3*6
          = 4 + 10 + 18
          = 32
```

Interpretation:

- large positive dot product: vectors point in similar directions
- near zero dot product: vectors are weakly aligned or orthogonal
- negative dot product: vectors point against each other

This is why attention uses dot products. A query vector and a key vector produce
a score:

```text
score = dot(query, key)
```

If the score is high, the query and key are aligned, so the token represented by
that key is likely relevant.

### Norm

A norm measures vector length.

The common L2 norm is:

```text
norm(x) = sqrt(x_1^2 + x_2^2 + ... + x_n^2)
```

Example:

```text
x = [3, 4]

norm(x) = sqrt(3^2 + 4^2)
        = sqrt(9 + 16)
        = sqrt(25)
        = 5
```

The norm is useful when you want to separate direction from magnitude.

### Cosine Similarity

Cosine similarity compares vector direction.

Formula:

```text
cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))
```

Worked example:

```text
a = [1, 0]
b = [2, 0]

dot(a, b) = 1*2 + 0*0 = 2
norm(a) = 1
norm(b) = 2

cosine_similarity(a, b) = 2 / (1 * 2) = 1
```

The vectors have different lengths, but they point in the same direction, so
their cosine similarity is 1.

Another example:

```text
a = [1, 0]
b = [0, 1]

dot(a, b) = 0
norm(a) = 1
norm(b) = 1

cosine_similarity(a, b) = 0 / (1 * 1) = 0
```

These vectors point at right angles. They are not directionally similar.

### Matrix Multiplication

Matrix multiplication is repeated dot products.

If:

```text
A: (m, n)
B: (n, p)
```

then:

```text
A @ B: (m, p)
```

The inner dimensions must match:

```text
(m, n) @ (n, p)
     ^     ^
     these must be equal
```

The result keeps the outer dimensions:

```text
(m, n) @ (n, p) -> (m, p)
 ^                 ^  ^
 left outer        result
       right outer
```

Worked example:

```text
A = [[1, 2, 3],
     [4, 5, 6]]

B = [[10, 20],
     [30, 40],
     [50, 60]]

A: (2, 3)
B: (3, 2)
A @ B: (2, 2)
```

Each output entry is a dot product between one row of `A` and one column of `B`.

```text
output[0, 0] = dot([1, 2, 3], [10, 30, 50])
             = 1*10 + 2*30 + 3*50
             = 10 + 60 + 150
             = 220

output[0, 1] = dot([1, 2, 3], [20, 40, 60])
             = 20 + 80 + 180
             = 280

output[1, 0] = dot([4, 5, 6], [10, 30, 50])
             = 40 + 150 + 300
             = 490

output[1, 1] = dot([4, 5, 6], [20, 40, 60])
             = 80 + 200 + 360
             = 640
```

So:

```text
A @ B = [[220, 280],
         [490, 640]]
```

### Transpose

Transpose swaps rows and columns.

```text
A = [[1, 2, 3],
     [4, 5, 6]]

A.T = [[1, 4],
       [2, 5],
       [3, 6]]
```

Shape changes:

```text
A:   (2, 3)
A.T: (3, 2)
```

Transpose is often used to make matrix multiplication dimensions line up.

Example:

```text
Q: (sequence, d_model)
K: (sequence, d_model)

Q @ K.T: (sequence, sequence)
```

This produces one score for every query-token/key-token pair.

## Linear Layers

A linear layer is matrix multiplication plus a bias.

For one input vector:

```text
y = x @ W + b
```

Shapes:

```text
x: (input_features)
W: (input_features, output_features)
b: (output_features)
y: (output_features)
```

With a batch:

```text
X: (batch, input_features)
W: (input_features, output_features)
b: (output_features)
Y = X @ W + b: (batch, output_features)
```

The same weight matrix is applied to every example in the batch. The batch
dimension is not mixed by the linear layer.

Worked example:

```text
x = [2, 3]

W = [[1, 10],
     [2, 20]]

b = [5, 7]
```

First multiply:

```text
x @ W = [
  2*1 + 3*2,
  2*10 + 3*20
]
= [8, 80]
```

Then add bias:

```text
y = [8, 80] + [5, 7]
  = [13, 87]
```

This is a tiny version of what happens inside every feed-forward layer.

## Shape Discipline

Always write shapes.

```text
x: (batch, features)
w: (features, outputs)
y = x @ w: (batch, outputs)
```

Shape checking catches mistakes before you run code.

Example:

```text
x: (32, 128)
w: (256, 64)
```

Can you compute `x @ w`?

No:

```text
(32, 128) @ (256, 64)
      ^       ^
      128 != 256
```

The inner dimensions do not match.

## AI Interpretation

- embeddings are vectors
- batches are stacked examples
- linear layers are matrix multiplications
- attention scores are dot products
- logits are score vectors
- softmax turns logits into probabilities

When you see a tensor operation, ask two questions:

1. What shape goes in and what shape comes out?
2. What does each axis mean?

## Common Mistakes

- Treating matrix multiplication like elementwise multiplication.
- Forgetting that `A @ B` and `B @ A` are usually different.
- Losing track of which axis is batch, sequence, feature, or vocabulary.
- Reducing over the wrong axis.
- Comparing raw dot products when vector lengths differ a lot.
- Adding tensors whose broadcasting behavior you do not understand.

## Practice

1. Compute `dot([1, 2, 3], [4, 5, 6])` by hand.
2. Compute the L2 norm of `[6, 8]`.
3. Compute cosine similarity between `[1, 0]` and `[3, 0]`.
4. Compute cosine similarity between `[1, 0]` and `[0, 2]`.
5. Multiply this matrix pair by hand:

```text
A = [[1, 2],
     [3, 4]]

B = [[5, 6],
     [7, 8]]
```

6. Write the shape of `Q @ K.T` when `Q: (10, 64)` and `K: (10, 64)`.
7. Write the shape of `X @ W + b` when:

```text
X: (32, 128)
W: (128, 4)
b: (4)
```

8. Explain why vector direction can matter more than vector length for semantic
   similarity.

## Project Checkpoint

Create a shape table for every operation in your tiny linear algebra library.

For each operation, include:

- input values
- input shapes
- output value
- output shape
- one sentence explaining what the operation means
