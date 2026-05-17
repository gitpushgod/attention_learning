# 05.2 Baselines and Metrics

## Purpose

Baselines tell you whether a more complex model is worth using. Metrics define what "better" means.

Without baselines, you do not know whether your model learned anything meaningful. Without appropriate metrics, you may optimize behavior that does not match the real task.

Reference for common metric implementations: https://scikit-learn.org/stable/api/sklearn.metrics.html

## What Is a Baseline?

A baseline is a simple method that sets a floor. It should be easy to understand, easy to implement, and hard to fool yourself with.

Examples:

- majority-class classifier
- random classifier with class priors
- mean-value regressor
- median-value regressor
- last-value predictor for time series
- keyword rule
- nearest-neighbor lookup
- unigram language model
- bigram language model
- bag-of-words classifier

If a complex model cannot beat a simple baseline, adding depth, attention, or more parameters is not the next move. First debug the data, labels, metric, training loop, and task framing.

## Why Baselines Matter

Suppose a binary classification dataset has 95 percent negative examples and 5 percent positive examples.

A model that always predicts negative gets:

```text
accuracy = 95%
```

That sounds strong until you realize it detects none of the positive cases.

A baseline exposes this. It tells you:

```text
95% accuracy is not impressive on this dataset.
```

Now you know accuracy alone is a poor metric for the goal.

## Classification Metrics

For binary classification:

```text
true positive:  predicted positive, actually positive
false positive: predicted positive, actually negative
true negative:  predicted negative, actually negative
false negative: predicted negative, actually positive
```

Accuracy:

```text
(TP + TN) / (TP + FP + TN + FN)
```

Precision:

```text
TP / (TP + FP)
```

Precision asks:

```text
When the model predicts positive, how often is it right?
```

Recall:

```text
TP / (TP + FN)
```

Recall asks:

```text
Of all real positives, how many did the model find?
```

F1:

```text
2 * precision * recall / (precision + recall)
```

F1 is useful when you need a single number that balances precision and recall, but it hides the tradeoff. Always inspect precision and recall separately when the costs of false positives and false negatives differ.

## Worked Confusion Matrix

Suppose:

```text
TP = 8
FP = 2
TN = 85
FN = 5
```

Then:

```text
accuracy  = (8 + 85) / 100 = 0.93
precision = 8 / (8 + 2)    = 0.80
recall    = 8 / (8 + 5)    = 0.615
```

The model looks strong by accuracy, decent by precision, and weaker by recall. Whether that is acceptable depends on the task. For medical screening, missing positives may be costly. For spam filtering, false positives may be costly because they hide real mail.

## Regression Metrics

Mean squared error:

```text
MSE = mean((prediction - target)^2)
```

Mean absolute error:

```text
MAE = mean(abs(prediction - target))
```

Root mean squared error:

```text
RMSE = sqrt(MSE)
```

MSE penalizes large errors more heavily than MAE. MAE is easier to interpret when the unit matters: if the target is dollars, MAE is average absolute dollar error.

Always compare regression models to simple baselines:

- predict the mean
- predict the median
- predict the previous value
- predict by group average

## Language Modeling Metrics

Language models are often trained with cross-entropy loss over next-token predictions.

For one target token, cross-entropy is:

```text
-log(probability assigned to the correct token)
```

If the model assigns high probability to the correct token, loss is low. If it assigns low probability, loss is high.

Perplexity is:

```text
perplexity = exp(cross_entropy)
```

Intuitively, perplexity is related to how many options the model is effectively choosing among. Lower is better, but perplexity is only comparable under the same tokenization, dataset, and evaluation setup.

Do not compare perplexity across different tokenizers casually. If tokenizer A produces shorter sequences than tokenizer B, the loss is computed over different units.

## Loss Versus Metric

The loss is optimized during training. The metric is how you judge behavior. They may differ.

Example:

```text
training loss: cross-entropy
metric: F1 on positive class
```

This is common. Cross-entropy is differentiable and useful for gradient-based optimization. F1 is not directly optimized by ordinary backpropagation, but it may better reflect the task.

When loss improves and metric does not, possible explanations include:

- metric is insensitive to probability calibration
- decision threshold is wrong
- class imbalance
- training objective does not match desired behavior
- validation distribution differs from training
- model improves easy examples but not important hard examples

## Thresholds

Many classifiers output probabilities or scores, then use a threshold.

```text
if probability_positive >= 0.5:
    predict positive
else:
    predict negative
```

Changing the threshold changes precision and recall.

Higher threshold:

- fewer positive predictions
- precision often increases
- recall often decreases

Lower threshold:

- more positive predictions
- precision often decreases
- recall often increases

Do not assume `0.5` is the right threshold. Choose thresholds based on validation data and task costs.

## Calibration

A model is calibrated if predicted probabilities match observed frequencies.

If a calibrated model assigns probability `0.8` to 100 examples, about 80 should be positive.

Accuracy does not measure calibration. A model can be accurate but overconfident. This matters when probabilities drive decisions, ranking, routing, or human review.

## Baseline Checklist

For any project, record:

- simplest baseline
- slightly stronger baseline
- expected baseline score before training
- actual baseline score
- model score
- metric definition
- split used
- whether the model beats the baseline by a meaningful margin

The phrase "meaningful margin" matters. A 0.1 percent improvement may not justify a model that is slower, more expensive, harder to maintain, or less interpretable.

## Practice

Compute accuracy, precision, recall, and F1 for:

```text
TP = 12
FP = 6
TN = 70
FN = 12
```

Then answer:

- Is this model better at precision or recall?
- What happens if false negatives are more costly than false positives?
- What baseline should you compare against?

## Project Checkpoint

Build a baseline lab for:

- classification
- regression
- next-token prediction

For each task, include:

- baseline method
- model method
- metric
- result table
- explanation of whether the model earned its complexity
