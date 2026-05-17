# Module 0 Exercises

## Section A: Terminal and Files

1. Print your current directory.
2. List the files in the repository root.
3. Create a temporary folder named `scratch_foundations`.
4. Create a text file in that folder.
5. Read the file from the terminal.
6. Search the repository for the word `attention`.
7. Explain the difference between an absolute path and a relative path.
8. Explain what the working directory is.

## Section B: Python Environment

1. Create a virtual environment named `.venv`.
2. Activate it.
3. Install `numpy`, `torch`, `pytest`, and `einops`.
4. Run a Python one-liner that imports NumPy and PyTorch.
5. Print the PyTorch version.
6. Print whether CUDA, MPS, or CPU is available.
7. Explain why a project should isolate dependencies.

## Section C: Data Formats

Create tiny examples of:

1. A `.txt` file with two lines.
2. A `.csv` file with a header and two rows.
3. A `.json` file with a nested object.
4. A `.jsonl` file with two records.
5. A `.yaml`-style config written as plain text.

Then answer:

6. Which format is easiest for plain text?
7. Which format is easiest for one-record-per-line datasets?
8. Which format is convenient for experiment config?
9. What can go wrong if data parsing is implicit?

## Section D: Git Basics

1. Run `git status`.
2. Modify a scratch file.
3. Run `git diff`.
4. Explain what changed.
5. Explain the difference between working tree and staged changes.
6. Explain why committing working milestones helps experiments.

Do not commit unless you intentionally want to save the state.

## Section E: Debugging

For a small Python script:

1. Add a deliberate bug.
2. Reproduce it.
3. Reduce the input to the smallest failing case.
4. Print intermediate values.
5. Fix the bug.
6. Write one sentence explaining the root cause.

Then answer:

7. Why is "it does not work" not enough information?
8. Why should you change one thing at a time?

## Section F: Testing

Write assertions for:

1. A function that adds two numbers.
2. A function that reverses a string.
3. A function that parses a JSON object.
4. A function that returns a list of fixed length.
5. A function that should fail on invalid input.

Then answer:

6. What is a regression test?
7. Why are shape tests useful in AI code?
8. Why do tests need small examples?

## Section G: Floating Point

1. Evaluate `0.1 + 0.2 == 0.3` in Python.
2. Use a tolerance-based comparison instead.
3. Compute a naive softmax on `[1000, 1001, 1002]` and observe what happens.
4. Fix it by subtracting the maximum value first.
5. Explain why both softmax formulas are mathematically equivalent.
6. Explain why lower precision can be useful.
7. Explain why lower precision can be risky.

## Section H: Randomness and Reproducibility

1. Generate five random numbers without setting a seed.
2. Run the script twice.
3. Set a Python random seed.
4. Run the script twice again.
5. Repeat with NumPy if installed.
6. Repeat with PyTorch if installed.
7. Explain what a seed does and does not guarantee.

## Section I: Measurement

1. Time a function once.
2. Time it 100 times.
3. Add warmup runs.
4. Report mean and median.
5. Change input size and record how timing changes.
6. Explain why a single timing result is weak evidence.
7. Explain what setup details must be reported with a benchmark.

## Section J: Hardware Basics

1. Explain CPU, RAM, disk, GPU, and VRAM in one sentence each.
2. Give one task that is CPU-friendly.
3. Give one task that is GPU-friendly.
4. Explain why moving data can be slower than computing on it.
5. Explain why a model can fit on disk but not in GPU memory.

## Section K: Processes and Ports

1. Explain what a process is.
2. Explain what a port is.
3. Explain what `localhost:8000` means.
4. Start a tiny local HTTP server if you know how, or write pseudocode for one.
5. Explain why inference systems are usually exposed as services.

## Section L: Reading Documentation

Pick one library function, such as `numpy.matmul` or `torch.matmul`.

Answer:

1. What inputs does it expect?
2. What output does it return?
3. What shape rules does it follow?
4. What errors might occur?
5. What example from the docs can you modify into your own tiny test?

## Section M: Engineering Log

Create a file named `learning_log.md` in your own notes.

Add sections:

- module
- date
- command
- expected result
- actual result
- shapes
- benchmark result
- bug
- fix
- next question

Write one entry for this module.
