# Module 7 Projects

## Project 7.1: Tiny Character Pre-Trainer

Train a small character-level language model.

Minimum deliverables:

- tokenizer or character vocabulary
- dataset builder
- train/validation split
- model config
- training loop
- validation loop
- checkpoint save/load
- sample generation
- loss curve
- tokens-per-second measurement
- explanation of input-target shifting
- one-batch overfit test

Your writeup must include:

```text
What is the objective?
Which tokens contribute to loss?
What shape is each tensor?
How do you know the loop is correct?
What failure did you debug?
```

## Project 7.2: Scaling Experiment

Train several model sizes on the same dataset.

Compare at least three configurations:

```text
small
medium
large
```

For each, report:

- parameter count
- model depth
- model width
- context length
- training tokens
- training loss
- validation loss
- tokens per second
- peak memory if available
- generated sample

Write an analysis:

- Which model learned fastest?
- Which model generalized best?
- Which was most efficient per token?
- Did larger always mean better?
- What would you change with twice the compute?

## Project 7.3: Training Failure Lab

Intentionally create and diagnose training failures.

Create at least five:

- wrong target shift
- missing causal mask
- too high learning rate
- loss over padding
- no optimizer step
- forgotten `zero_grad`
- validation with dropout enabled
- checkpoint resume without optimizer state

For each failure, document:

- what you changed
- symptom in logs
- root cause
- fix
- test that would catch it next time

## Project 7.4: Checkpoint and Resume Drill

Add robust checkpointing to a training script.

Deliverables:

- checkpoint save function
- checkpoint load function
- model state
- optimizer state
- scheduler state
- step number
- config/tokenizer metadata
- random seed metadata
- resume test output
- explanation of what would break if optimizer state were missing

## Project 7.5: Compute and Memory Budget Report

Write a budget report for a hypothetical training run.

Choose a model size and estimate:

- parameter memory
- gradient memory
- AdamW state memory
- activation-memory risk
- expected tokens per step
- expected tokens per second
- total training tokens
- number of steps
- checkpoint size
- validation frequency
- likely bottleneck

Then write a recommendation:

```text
Should you scale parameters, tokens, context length, or data quality first?
```

Justify the answer using the Module 7 research trail.
