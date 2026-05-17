# 00.3 Git, Data Formats, and Debugging

## Purpose

This submodule gives you the operational habits needed before model work becomes complex.

## Git Basics

Use Git to track working states:

```bash
git status
git diff
git add path
git commit -m "message"
git log --oneline
```

Understand:

- working tree
- staged changes
- commit
- branch
- diff

## Data Formats

Common formats:

- `.txt`: plain text
- `.csv`: tables
- `.json`: nested structured objects
- `.jsonl`: one JSON object per line, common for datasets
- `.yaml`: readable configuration
- `.pt`, `.pth`, `.safetensors`: model artifacts
- `.npy`, `.npz`: NumPy arrays

## Debugging Loop

1. Reproduce the problem.
2. Reduce it to the smallest case.
3. State expected behavior.
4. Inspect actual behavior.
5. Change one thing.
6. Verify the fix.

## Practice

Create tiny `.txt`, `.csv`, `.json`, and `.jsonl` files. Write down how each should be parsed.

## Project Checkpoint

Create a debugging note for one deliberate bug: symptom, smallest reproduction, root cause, and fix.
