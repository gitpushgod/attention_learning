# Module 2 Exercises

For every calculation, show the intermediate steps. A correct final number is
not enough for this module. The goal is to practice explaining the math.

## Linear Algebra

### 1. Dot Product

Compute:

```text
dot([1, 2, 3], [4, 5, 6])
```

Show:

- the pairwise multiplications
- the sum
- one sentence explaining whether the vectors are positively aligned

### 2. Dot Product Interpretation

For query:

```text
q = [2, 1]
```

and keys:

```text
k1 = [2, 1]
k2 = [0, 2]
k3 = [-1, -1]
```

Compute:

```text
dot(q, k1)
dot(q, k2)
dot(q, k3)
```

Then rank the keys from most aligned to least aligned.

### 3. Matrix Multiplication

Multiply:

```text
A = [[1, 2, 3],
     [4, 5, 6]]

B = [[7,  8],
     [9,  10],
     [11, 12]]
```

Show each output entry as a row-column dot product.

### 4. Shape Validity

For each pair, say whether `A @ B` is valid. If valid, give the output shape. If
invalid, explain which dimensions do not match.

```text
A: (4, 8),  B: (8, 2)
A: (4, 8),  B: (4, 2)
A: (10, 64), B: (64, 10)
A: (32, 128), B: (128, 768)
```

### 5. Norm

Compute the L2 norm of:

```text
[6, 8]
```

Show the square, sum, and square-root steps.

### 6. Cosine Similarity

Compute cosine similarity for:

```text
a = [1, 2]
b = [2, 4]
```

Then compute cosine similarity for:

```text
a = [1, 0]
c = [0, 3]
```

Explain why the first pair has higher cosine similarity.

### 7. Linear Layer Shapes

Given:

```text
X: (batch=16, input_features=128)
W: (input_features=128, output_features=32)
b: (output_features=32)
```

Write the shape of:

```text
X @ W
X @ W + b
```

Explain why the bias can be added to every row.

## Calculus and Gradients

### 8. Derivative as Local Slope

For:

```text
y = x^2
```

compute:

```text
dy/dx at x = 3
dy/dx at x = -3
dy/dx at x = 0
```

For each one, say whether increasing `x` slightly increases, decreases, or
barely changes `y`.

### 9. Numerical Slope Check

Use:

```text
y = x^2
x = 3
small step = 0.01
```

Compute:

```text
(3.01^2 - 3.00^2) / 0.01
```

Compare it to the derivative `2x` at `x = 3`.

### 10. Squared Error Direction

For:

```text
loss = (prediction - target)^2
```

answer both cases:

```text
prediction = 8, target = 5
prediction = 2, target = 5
```

For each case:

- compute `d loss / d prediction`
- say whether gradient descent should increase or decrease the prediction
- explain why in plain language

### 11. Chain Rule

Use the chain rule for:

```text
z = 2x - 1
y = z^3
```

Compute:

```text
dz/dx
dy/dz
dy/dx
dy/dx at x = 3
```

Show the intermediate value of `z` at `x = 3`.

### 12. Two-Step Backpropagation

Given:

```text
prediction = w * x
loss = (prediction - target)^2
```

with:

```text
w = 2
x = 4
target = 10
```

Compute:

- prediction
- loss
- `d loss / d prediction`
- `d prediction / d w`
- `d loss / d w`

Then apply one update with:

```text
learning_rate = 0.1
```

Explain why `w` moved in that direction.

### 13. Gradient Descent Behavior

Suppose:

```text
parameter = 5
gradient = 20
```

Compute the new parameter for:

```text
learning_rate = 0.001
learning_rate = 0.1
learning_rate = 10
```

Explain which step seems tiny, which seems reasonable, and which may overshoot.

### 14. Vanishing and Exploding Gradients

Compute:

```text
0.5 * 0.5 * 0.5 * 0.5 * 0.5
2 * 2 * 2 * 2 * 2
```

Explain how these products relate to the chain rule in deep networks.

## Probability

### 15. Valid Distributions

For each list, say whether it is a valid probability distribution. Explain why.

```text
[0.2, 0.3, 0.5]
[0.2, 0.3, 0.6]
[1.2, -0.2, 0.0]
```

### 16. Expectation

Compute the expected value:

```text
X = 0 with probability 0.8
X = 10 with probability 0.2
```

Explain why the expected value does not need to be one of the possible outcomes.

### 17. Softmax by Hand

Compute softmax for:

```text
logits = [2, 1, 0]
```

Use:

```text
exp(2) ~= 7.389
exp(1) ~= 2.718
exp(0) = 1
```

Show:

- exponentials
- sum of exponentials
- normalized probabilities

### 18. Cross-Entropy

The class probabilities are:

```text
cat:  0.70
dog:  0.20
bird: 0.10
```

The correct class is `dog`.

Compute:

```text
cross_entropy = -log(P(correct class))
```

Use:

```text
log(0.20) ~= -1.609
```

Explain why the loss would be lower if `P(dog)` were `0.80`.

### 19. Entropy

Compare:

```text
p = [0.5, 0.5]
q = [0.99, 0.01]
```

Without doing exact arithmetic, explain which has higher entropy and why.

### 20. Sampling

Given:

```text
cat:  0.70
dog:  0.20
bird: 0.10
```

Use intervals on `[0, 1]` to decide what token is sampled for each random number:

```text
0.15
0.72
0.95
```

## Numerical Stability

### 21. Naive Softmax Failure

Explain what can go wrong when computing:

```text
softmax([1000, 1001, 1002])
```

with the naive formula:

```text
exp(x_i) / sum(exp(x))
```

### 22. Stable Softmax

Compute stable softmax for:

```text
[1000, 1001, 1002]
```

Show:

- the maximum value
- shifted logits
- exponentials of shifted logits
- normalized probabilities

Use:

```text
exp(-2) ~= 0.135
exp(-1) ~= 0.368
exp(0) = 1
```

### 23. Equivalence Proof

Explain why:

```text
softmax(x)
```

and:

```text
softmax(x - max(x))
```

produce the same probabilities.

Your explanation should mention the common factor that cancels out.

### 24. Log Safety

Explain why:

```text
log(0)
```

is dangerous in cross-entropy code.

Then explain one way stable framework implementations avoid this problem.

### 25. Debugging Stability

A training run produces `nan` loss after a few hundred steps.

List five things you would inspect, and for each one explain what failure you are
looking for.
