# Module 7 Exercises

Show intermediate steps for every calculation. For written answers, include one
example and one failure mode.

## Training Loop

1. Write pseudocode for a decoder-only transformer pre-training step.
2. For each line of pseudocode, identify whether it happens during data loading,
   forward pass, loss calculation, backward pass, optimizer update, or logging.
3. Given:

```text
tokens = [4, 9, 2, 7, 5]
```

write the `input` and `target` sequences for next-token prediction.

4. Given:

```text
B = 8
T = 128
V = 32000
```

write the shapes of `input_ids`, `targets`, `logits`, `logits_flat`, and
`targets_flat`.

5. Explain why validation should use `model.eval()` and `no_grad()`.
6. Explain what happens if you forget `optimizer.zero_grad()`.
7. Explain what happens if you forget `optimizer.step()`.
8. Design a tiny overfit test for one batch.

## Pre-Training Objectives

1. Create next-token prediction examples from:

```text
[1, 2, 3, 4, 5, 6]
```

2. Create a masked-language-modeling example from the same sequence.
3. Explain why masked language modeling can use right context but decoder-only
   generation cannot.
4. Give one example of data leakage in pre-training.
5. Give one example of target leakage caused by an incorrect mask.
6. Write an objective spec for a character-level model:

```text
raw data
tokenization
input construction
target construction
masking
loss
validation split
```

## Memory and Optimization

1. Estimate parameter memory for 100 million parameters in FP16.
2. Add FP16 gradient memory.
3. Add FP32 AdamW first and second moment memory.
4. Add FP32 master weights.
5. Compute the total before activations.
6. Explain why activation memory can still dominate for long sequences.
7. Sketch a warmup plus decay schedule.
8. Explain what can happen if warmup is too short.
9. Explain why AdamW decouples weight decay from the gradient update.
10. Explain when gradient clipping helps and when it only hides a deeper problem.

## Checkpointing

1. Write a checkpoint dictionary for a PyTorch training run.
2. Explain why saving only model weights is not enough for resumable training.
3. Explain why the tokenizer/config should be saved with the checkpoint.
4. Design a resume test:

```text
train -> save -> continue
load -> continue
compare
```

5. List three signs that checkpoint loading silently failed.

## Scaling

1. Estimate FP16 parameter memory for:

```text
100M parameters
1B parameters
7B parameters
```

2. Compute tokens per second for:

```text
batch_size = 16
sequence_length = 1024
steps_per_second = 2.5
```

3. Explain why doubling context length can be expensive for attention.
4. Explain data parallelism in your own words.
5. Explain tensor parallelism in your own words.
6. Explain pipeline parallelism in your own words.
7. Explain why more devices do not always mean proportional speedup.
8. Design a small scaling experiment across three model widths.

## Reading Notes

Choose two papers from the Module 7 research trail. For each:

1. State the paper's main question.
2. State the training or scaling result you should remember.
3. State one engineering implication.
4. State one limitation or caveat.
5. Write one experiment you would run after reading it.
