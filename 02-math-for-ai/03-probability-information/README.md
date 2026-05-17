# 02.3 Probability and Information

## Purpose

Models often output uncertainty, not just answers.

A classifier does not usually say only:

```text
class = cat
```

It often says something closer to:

```text
cat: 0.72
dog: 0.21
bird: 0.07
```

Those numbers are probabilities. They let the system represent uncertainty,
compare alternatives, compute losses, and sample outputs.

Language models are probability models. At each generation step, they assign a
probability to each possible next token.

## Probability

A probability is a number between 0 and 1.

```text
0 means impossible
1 means certain
```

Examples:

```text
P(rain) = 0.20
P(no rain) = 0.80
```

If the possibilities are mutually exclusive and exhaustive, their probabilities
sum to 1.

```text
P(rain) + P(no rain) = 1
```

## Probability Distributions

A probability distribution assigns probabilities to possible outcomes.

Example:

```text
red:   0.50
green: 0.25
blue:  0.25
```

This is valid because:

```text
0.50 >= 0
0.25 >= 0
0.25 >= 0
0.50 + 0.25 + 0.25 = 1.00
```

Invalid distribution:

```text
red:   0.80
green: 0.70
blue: -0.50
```

Problems:

- probabilities cannot be negative
- the values do not represent a valid normalized uncertainty model

## Random Variables

A random variable is a variable whose value depends on an uncertain outcome.

Example:

```text
X = number shown by a six-sided die
```

Possible values:

```text
1, 2, 3, 4, 5, 6
```

For a fair die:

```text
P(X = 1) = 1/6
P(X = 2) = 1/6
...
P(X = 6) = 1/6
```

In machine learning, a predicted class can be treated as a random variable.

```text
Y = predicted next token
```

The model gives a distribution over possible values of `Y`.

## Expectation

Expectation is the probability-weighted average value.

Formula:

```text
E[X] = sum over outcomes of probability(outcome) * value(outcome)
```

Example:

```text
X can be 0 with probability 0.75
X can be 10 with probability 0.25
```

Expectation:

```text
E[X] = 0.75*0 + 0.25*10
     = 0 + 2.5
     = 2.5
```

The expected value does not need to be one of the possible outcomes. It is a
long-run average.

In training, a loss is often interpreted as an average penalty over data.

## Logits

Models often produce logits before probabilities.

A logit is an unnormalized score.

Example:

```text
cat:  3.0
dog:  1.0
bird: -2.0
```

These are not probabilities:

- they can be negative
- they do not sum to 1
- they are not bounded by 0 and 1

Logits are useful because models can output any real number. Softmax converts
those scores into probabilities.

## Softmax

Softmax turns logits into a probability distribution.

Formula:

```text
softmax(x_i) = exp(x_i) / sum_j exp(x_j)
```

Step by step:

1. Exponentiate every logit to make it positive.
2. Sum the exponentials.
3. Divide each exponential by the sum.

Worked example:

```text
logits = [2, 1, 0]
```

Exponentiate:

```text
exp(2) ~= 7.389
exp(1) ~= 2.718
exp(0) = 1
```

Sum:

```text
7.389 + 2.718 + 1 = 11.107
```

Normalize:

```text
7.389 / 11.107 ~= 0.665
2.718 / 11.107 ~= 0.245
1.000 / 11.107 ~= 0.090
```

So:

```text
softmax([2, 1, 0]) ~= [0.665, 0.245, 0.090]
```

The largest logit gets the largest probability, but every class receives some
probability.

## Why Exponentials?

Exponentials make score differences matter multiplicatively.

If one logit is 1 larger than another:

```text
exp(a + 1) / exp(a) = exp(1) ~= 2.718
```

So a one-point logit advantage means about 2.7 times as much unnormalized mass.

If one logit is 2 larger:

```text
exp(a + 2) / exp(a) = exp(2) ~= 7.389
```

The bigger the gap, the sharper the distribution.

## Cross-Entropy

Cross-entropy measures how much probability the model assigned to the correct
answer.

In this module, `log` means the natural logarithm, which is the default in most
machine learning loss formulas.

For one correct class:

```text
cross_entropy = -log(probability assigned to correct class)
```

If the model gives high probability to the correct class, the loss is low.

```text
correct probability = 0.90
loss = -log(0.90) ~= 0.105
```

If the model gives low probability to the correct class, the loss is high.

```text
correct probability = 0.01
loss = -log(0.01) ~= 4.605
```

This strongly punishes confident wrong predictions.

### Cross-Entropy Worked Example

Suppose the classes are:

```text
0: cat
1: dog
2: bird
```

The correct class is `dog`, so the target index is `1`.

The model predicts:

```text
cat:  0.70
dog:  0.20
bird: 0.10
```

The correct-class probability is:

```text
P(dog) = 0.20
```

Cross-entropy:

```text
loss = -log(0.20)
     ~= 1.609
```

If the model improves:

```text
cat:  0.10
dog:  0.80
bird: 0.10
```

then:

```text
loss = -log(0.80)
     ~= 0.223
```

The loss is much lower because the model assigned more probability to the
correct class.

## Likelihood and Negative Log-Likelihood

Likelihood is the probability assigned to observed data.

If the true next token is `"cat"` and the model assigns:

```text
P("cat") = 0.30
```

then the likelihood for that observation is `0.30`.

Training often minimizes negative log-likelihood:

```text
negative_log_likelihood = -log(likelihood)
```

For one correct class, this is the same as cross-entropy.

Why use logs?

Probabilities for sequences multiply:

```text
P(sequence) = P(token_1) * P(token_2) * ... * P(token_n)
```

Products of many small probabilities become tiny. Logs turn products into sums:

```text
log(P(sequence)) = log(P(token_1)) + log(P(token_2)) + ... + log(P(token_n))
```

Sums are easier and more stable to optimize.

## Entropy

Entropy measures uncertainty in a distribution.

Low entropy means the distribution is confident or concentrated.

```text
[0.98, 0.01, 0.01]
```

High entropy means the distribution is spread out.

```text
[0.33, 0.33, 0.34]
```

Formula:

```text
entropy = -sum_i p_i * log(p_i)
```

Uniform distributions have high entropy because many outcomes are plausible.

Sharp distributions have low entropy because one outcome dominates.

Worked example:

```text
p = [0.5, 0.5]
```

Entropy:

```text
entropy = -(0.5*log(0.5) + 0.5*log(0.5))
        ~= -(0.5*(-0.693) + 0.5*(-0.693))
        ~= 0.693
```

Sharp example:

```text
p = [1.0, 0.0]
```

Entropy:

```text
entropy = 0
```

There is no uncertainty.

The `0.0 * log(0.0)` term is treated as `0` by convention, because the limiting
value of `p * log(p)` approaches `0` as `p` approaches `0` from the positive
side.

## Sampling

Sampling chooses an outcome using probabilities.

Example:

```text
cat:  0.70
dog:  0.20
bird: 0.10
```

One way to sample:

1. Draw a random number between 0 and 1.
2. Assign intervals to outcomes:

```text
cat:  [0.00, 0.70)
dog:  [0.70, 0.90)
bird: [0.90, 1.00]
```

3. Pick the class whose interval contains the random number.

If the random number is `0.83`, choose `dog`.

Sampling does not always pick the most likely class. That is the point: it lets
the model produce varied outputs.

## Temperature

Temperature changes how sharp or random a distribution is.

Temperature is applied to logits before softmax:

```text
softmax(logits / temperature)
```

Low temperature makes the distribution sharper.

```text
temperature < 1
```

High temperature makes the distribution flatter.

```text
temperature > 1
```

Example logits:

```text
[3, 1, 0]
```

With low temperature:

```text
[3, 1, 0] / 0.5 = [6, 2, 0]
```

The biggest logit becomes much more dominant.

With high temperature:

```text
[3, 1, 0] / 2 = [1.5, 0.5, 0]
```

The gaps shrink, so the probabilities become less concentrated.

## Calibration

Calibration asks whether predicted probabilities match real-world frequencies.

If a model says "70% confident" on 100 examples, then a well-calibrated model
should be correct on about 70 of them.

A model can be accurate but poorly calibrated. For example, it might usually
choose the right class but report 99% confidence too often.

Calibration matters when probabilities drive decisions, thresholds, routing, or
human review.

## AI Interpretation

- logits are raw model scores
- softmax turns logits into probabilities
- cross-entropy trains the model to increase probability on correct answers
- entropy describes how spread out a distribution is
- sampling turns a distribution into an actual output
- temperature controls randomness during generation

## Common Mistakes

- Treating logits as probabilities.
- Forgetting probabilities must sum to 1.
- Thinking softmax changes the ranking of logits. It preserves the ranking.
- Thinking cross-entropy only cares about the top class. It cares about the
  probability assigned to the correct class.
- Treating high confidence as the same thing as correctness.
- Ignoring calibration when probabilities are used operationally.

## Practice

1. Check whether `[0.2, 0.3, 0.5]` is a valid probability distribution.
2. Check whether `[0.2, 0.3, 0.6]` is valid.
3. Compute the expected value for:

```text
X = 0 with probability 0.8
X = 10 with probability 0.2
```

4. Compute softmax for logits `[2, 1, 0]` using the worked-example steps.
5. If the correct-class probability is `0.25`, compute cross-entropy.
6. Compare the entropy of `[0.5, 0.5]` and `[0.99, 0.01]`.
7. Explain why temperature greater than 1 makes generation more random.
8. Explain why a model can be accurate but poorly calibrated.

## Project Checkpoint

Create a tiny classifier output with logits, probabilities, and cross-entropy
loss.

Include:

- raw logits
- softmax probabilities
- the target class
- correct-class probability
- cross-entropy calculation
- a short explanation of how the loss would change if the correct-class logit
  increased
