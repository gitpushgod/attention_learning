# 02.4 Numerical Stability

## Purpose

Mathematically correct formulas can still fail on computers.

Real computers use finite precision. They cannot represent every real number,
and they cannot represent infinitely large or infinitely small values. Numerical
stability is the discipline of writing mathematically equivalent code that is
less likely to overflow, underflow, divide by zero, or lose important precision.

In AI engineering, numerical stability affects:

- whether training runs at all
- whether loss becomes `nan`
- whether gradients explode
- whether low-precision inference is reliable
- whether probabilities are meaningful
- whether metrics can be trusted

## Floating-Point Numbers

Most model code uses floating-point numbers.

Floating-point values approximate real numbers with limited precision. Common
types:

```text
float64: high precision, more memory
float32: common default for training
float16: lower precision, faster on many accelerators
bfloat16: lower precision, wider exponent range than float16
```

Lower precision can be faster, but it gives you less room for numerical error.

## Overflow

Overflow happens when a number is too large to represent.

Example:

```text
exp(1000)
```

The mathematical value exists, but it is enormous. In many floating-point
systems this becomes:

```text
inf
```

Once `inf` enters a computation, it can quickly produce unusable results.

## Underflow

Underflow happens when a positive number is too small to represent accurately.

Example:

```text
exp(-1000)
```

Mathematically, this is a tiny positive number. On a computer it may become:

```text
0
```

That can be fine in some contexts, but dangerous in others. For example:

```text
log(0)
```

is undefined and often produces:

```text
-inf
```

## Division by Near-Zero

Division by a very small number can create huge values.

Example:

```text
1 / 0.000001 = 1000000
```

In model code, this can happen in normalization:

```text
x / norm(x)
```

If `norm(x)` is zero or nearly zero, the result can explode.

A common fix is adding a small epsilon:

```text
x / (norm(x) + epsilon)
```

where:

```text
epsilon = 1e-8
```

The epsilon prevents division by exactly zero and reduces the risk from tiny
denominators.

## Catastrophic Cancellation

Subtracting similar large numbers can destroy precision.

Example:

```text
1000000.01 - 1000000.00 = 0.01
```

Mathematically this is simple. But if the stored values cannot represent the
small difference precisely, the result can be inaccurate.

This matters when a computation tries to recover a small signal by subtracting
two large nearly equal values.

## Stable Softmax

Naive softmax:

```text
softmax(x_i) = exp(x_i) / sum_j exp(x_j)
```

This is mathematically correct, but unsafe for large logits.

Example:

```text
x = [1000, 1001, 1002]
```

Naive computation requires:

```text
exp(1000)
exp(1001)
exp(1002)
```

These can overflow.

Stable softmax subtracts the maximum logit first:

```text
softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
```

For:

```text
x = [1000, 1001, 1002]
max(x) = 1002
```

Shifted values:

```text
[1000 - 1002, 1001 - 1002, 1002 - 1002]
= [-2, -1, 0]
```

Now compute:

```text
exp(-2) ~= 0.135
exp(-1) ~= 0.368
exp(0) = 1
```

Sum:

```text
0.135 + 0.368 + 1 = 1.503
```

Probabilities:

```text
0.135 / 1.503 ~= 0.090
0.368 / 1.503 ~= 0.245
1.000 / 1.503 ~= 0.665
```

So:

```text
softmax([1000, 1001, 1002]) ~= [0.090, 0.245, 0.665]
```

No overflow was required.

## Why Subtracting the Max Works

Softmax is unchanged if you subtract the same constant from every logit.

Start with:

```text
softmax(x_i) = exp(x_i) / sum_j exp(x_j)
```

Subtract constant `c`:

```text
exp(x_i - c) / sum_j exp(x_j - c)
```

Use exponent rules:

```text
exp(x_i - c) = exp(x_i) * exp(-c)
```

So:

```text
exp(x_i - c) / sum_j exp(x_j - c)
= exp(x_i)*exp(-c) / sum_j exp(x_j)*exp(-c)
```

The same factor `exp(-c)` appears in the numerator and denominator, so it
cancels:

```text
= exp(x_i) / sum_j exp(x_j)
```

The probabilities are mathematically identical. Choosing `c = max(x)` makes the
largest shifted logit equal to 0, so the largest exponential is `exp(0) = 1`.

## Stable Cross-Entropy

Cross-entropy for a correct class is:

```text
loss = -log(softmax(logits)[target])
```

A naive implementation might compute softmax first and then take a log.

This can be unstable:

- softmax can overflow before normalization
- very small probabilities can underflow to zero
- `log(0)` produces `-inf`

Stable implementations combine log-softmax and negative log-likelihood.

The stable idea is:

```text
log_softmax(x_i) = x_i - log(sum_j exp(x_j))
```

With the max trick:

```text
log_sum_exp(x) = max(x) + log(sum_j exp(x_j - max(x)))
```

Then:

```text
cross_entropy = -log_softmax(logits[target])
```

Framework functions like PyTorch `cross_entropy` use stable fused logic. That is
why production code usually passes logits directly to the loss function instead
of manually applying softmax first.

## Gradient Stability

Training can fail even when forward values look reasonable.

### Exploding Gradients

Exploding gradients are gradients that become extremely large.

Symptoms:

- loss suddenly becomes huge
- parameters become `inf` or `nan`
- training diverges after appearing stable

One mitigation is gradient clipping:

```text
if norm(gradient) > threshold:
    scale gradient down to threshold
```

This limits the size of the update.

### Vanishing Gradients

Vanishing gradients are gradients that become extremely small.

Symptoms:

- early layers learn slowly
- loss barely changes
- gradients print as zeros or near-zeros

Mitigations include:

- residual connections
- normalization layers
- better initialization
- activation functions with healthier derivatives
- architecture choices that improve gradient flow

## Mixed Precision

Mixed precision uses lower-precision numbers for speed while keeping some values
in higher precision for stability.

Example:

- many matrix multiplications use float16 or bfloat16
- some accumulations use float32
- optimizer state may use float32

Loss scaling is sometimes used with float16 training. It multiplies the loss by
a scale factor before backpropagation so tiny gradients do not underflow as
easily, then unscales gradients before the optimizer step.

## Practical Stability Checklist

When model code produces `nan`, `inf`, or unstable loss, check:

- Are logits being passed directly to a stable cross-entropy function?
- Is softmax implemented with max subtraction?
- Are you taking `log` of values that might be zero?
- Are denominators protected with epsilon where appropriate?
- Are gradients exploding?
- Is the learning rate too high?
- Did a reduction accidentally sum instead of average?
- Is the dtype too low precision for this operation?
- Are inputs normalized to a reasonable scale?

## AI Examples

Stability affects:

- softmax
- cross-entropy
- layer norm
- attention scores
- mixed precision
- gradient clipping
- quantization
- probability calibration
- metric computation

## Common Mistakes

- Implementing softmax naively with large logits.
- Applying softmax before a framework cross-entropy function that expects logits.
- Adding epsilon everywhere without understanding what denominator is risky.
- Ignoring `nan` until late in training.
- Assuming float16 behaves like float32.
- Looking only at loss and never inspecting gradient norms.
- Forgetting that mathematically equivalent formulas can behave differently on
  finite-precision hardware.

## Practice

1. Explain why `exp(1000)` can break naive softmax.
2. Compute stable softmax for `[1000, 1001, 1002]` by subtracting the max.
3. Prove that subtracting the same constant from every softmax logit does not
   change the output probabilities.
4. Explain why `log(0)` is dangerous in cross-entropy.
5. Give one example where adding epsilon prevents division by zero.
6. Explain why a learning rate that is too high can create numerical instability.
7. Explain why mixed precision can be faster but riskier.

## Project Checkpoint

Write a short note: "Three numerical bugs I expect in ML code and how I would
test for them."

For each bug, include:

- the formula or operation involved
- what failure would look like
- a tiny input that could trigger the problem
- a safer implementation
- a test you would add
